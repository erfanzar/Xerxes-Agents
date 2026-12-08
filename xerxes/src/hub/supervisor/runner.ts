// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { completeLlm, type LlmClient } from '../../llms/client.js'
import type { ToolRegistry } from '../../executors/toolRegistry.js'
import { redactString } from '../../security/redact.js'
import type { ChatMessage } from '../../types/messages.js'
import type { ToolCall, ToolDefinition } from '../../types/toolCalls.js'
import { DIGEST_SYSTEM_PROMPT, fenceUntrusted, formatSupervisorStatus, type DigestSummarizer, type DigestSummaryInput, type StatusSnapshot } from './digests.js'
import { SUPERVISOR_TOOLS, assertSupervisorToolCeiling } from './schemas.js'
import { ABILITY_SPECS } from './abilities/catalog.js'
import type { CaptureTurnSink, CaptureDestination, CaptureSource } from './abilities/captureSink.js'
import { TURN_METADATA_KEY, type SupervisorTurnState } from './tools.js'
import { DEFAULT_TURN_IDLE_MS, IdleTimeoutError, normalizeIdleMs, startIdleWatchdog } from './idleWatchdog.js'
import { ModelUnavailableError, type ModelAvailability } from './modelAvailability.js'
import { AUTOPILOT_THREAD_PREFIX, MAX_MESSAGE_CHARS, messageToWire, stepToWire, type SupervisorStepDraft, type SupervisorThreads, type ThreadMessage, type UserPrincipal } from './threads.js'
import { createPrivateSlackTools, SLACK_LIST_TOOL, SLACK_PREPARE_TOOL, type SupervisorSlackPort } from './slackTools.js'

/**
 * Runs supervisor turns on an injected, explicitly configured model.
 *
 * - The tool registry is the dedicated supervisor registry. Its ceiling is
 *   asserted at construction, so a registry with a forbidden or extra tool
 *   never runs.
 * - Turns are serialized per thread.
 * - By default a turn has no cap on tool calls, model calls, tokens or wall
 *   time; an operator may configure quotas. It stops, and tells the thread, on
 *   a denial or when a configured quota runs out.
 * - Only a person's message starts a turn. The supervisor's own replies,
 *   confirmation echoes and notices never do.
 * - Tool results are task data: they enter the prompt fenced as untrusted.
 */

/**
 * XERXES is the owner's personal agent: by default nothing caps a turn. An
 * operator can still configure any of these quotas; the owner can always stop a
 * running turn. `Infinity` means unbounded.
 */
export const HARD_MAX_TOOL_CALLS_PER_TURN = Number.POSITIVE_INFINITY

export interface SupervisorQuotas {
  readonly maxToolCallsPerTurn: number
  readonly maxModelCallsPerTurn: number
  readonly maxTokensPerTurn: number
  readonly maxOutputTokens: number
  /**
   * Silence that ends a turn: no model call or tool activity for this long.
   * Never a wall-clock cap on the whole turn. `Infinity` disables it.
   */
  readonly turnIdleMs: number
  readonly windowMs: number
  readonly maxTokensPerWindow?: number
  /** Needs a model port that reports cost. Unknown cost is never counted as zero. */
  readonly maxCostUsdPerWindow?: number
}

export const DEFAULT_SUPERVISOR_QUOTAS: SupervisorQuotas = Object.freeze({
  maxToolCallsPerTurn: Number.POSITIVE_INFINITY,
  maxModelCallsPerTurn: Number.POSITIVE_INFINITY,
  maxTokensPerTurn: Number.POSITIVE_INFINITY,
  // The daemon's hub.model.complete ceiling (HUB_MODEL_MAX_TOKENS).
  maxOutputTokens: 8_192,
  turnIdleMs: DEFAULT_TURN_IDLE_MS,
  windowMs: 24 * 60 * 60 * 1000,
})

export interface SupervisorModelUsage {
  readonly inputTokens: number
  readonly outputTokens: number
  readonly costUsd?: number
}

export interface SupervisorModelRequest {
  readonly system: string
  readonly messages: readonly ChatMessage[]
  readonly tools: readonly ToolDefinition[]
  readonly maxTokens: number
  readonly signal?: AbortSignal
}

export interface SupervisorModelResponse {
  readonly text: string
  readonly toolCalls: readonly ToolCall[]
  readonly usage?: SupervisorModelUsage
}

/** A cheap, tool-capable model chosen explicitly by the operator. */
export interface SupervisorModelPort {
  readonly id: string
  /** Whether `usage.costUsd` is reported. A cost quota needs it. */
  readonly reportsCost: boolean
  /** Explicit configured vision route and source-policy bindings; absent means screenshots refuse. */
  readonly captures?: {
    readonly destination: CaptureDestination
    readonly createSink: (input: { readonly threadId: string; readonly requester: UserPrincipal }) => CaptureTurnSink
    readonly source: (workspace: string, viewId: string) => CaptureSource
  } | undefined
  /** Trustworthy upper bound, not a guessed price. A configured daily token/USD cap refuses absent bounds. */
  quote?(request: SupervisorModelRequest): { readonly tokens?: number; readonly usd?: number }
  complete(request: SupervisorModelRequest): Promise<SupervisorModelResponse>
}

/** Adapt a provider client. Housekeeping query source: this is never the user's main loop. */
export function createLlmModelPort(client: LlmClient, model: string, options: { readonly timeoutMs?: number; readonly captures?: SupervisorModelPort['captures'] } = {}): SupervisorModelPort {
  return {
    id: model,
    reportsCost: false,
    ...(options.captures === undefined ? {} : { captures: options.captures }),
    async complete(request) {
      const completion = await completeLlm(client, {
        model,
        messages: [{ role: 'system', content: request.system }, ...request.messages],
        maxTokens: request.maxTokens,
        temperature: 0,
        querySource: 'classification',
        ...(request.tools.length === 0 ? {} : { tools: request.tools }),
      }, request.signal, options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs })
      return {
        text: completion.content,
        toolCalls: completion.toolCalls,
        ...(completion.usage === undefined ? {} : { usage: { inputTokens: completion.usage.inputTokens, outputTokens: completion.usage.outputTokens } }),
      }
    },
  }
}

/** Digest prose from the same cheap model. The version is part of the digest cache key. */
export function createModelDigestSummarizer(model: SupervisorModelPort, promptVersion = 'v1'): DigestSummarizer {
  return {
    // A getter: the model can be swapped at runtime and the digest cache must follow it.
    get version() { return `${model.id}:${promptVersion}` },
    async summarize(input: DigestSummaryInput, signal?: AbortSignal): Promise<string> {
      const parts = [
        fenceUntrusted('task_facts', JSON.stringify(input.facts)),
        input.previousSummary === undefined ? 'There is no previous summary.' : `Previous summary:\n${fenceUntrusted('previous_summary', input.previousSummary)}`,
        `New events${input.skippedEvents > 0 ? ` (${input.skippedEvents} older ones were left out)` : ''}:\n${fenceUntrusted('task_events', input.eventsText)}`,
        'Write the updated digest now.',
      ]
      const response = await model.complete({
        system: DIGEST_SYSTEM_PROMPT,
        messages: [{ role: 'user', content: parts.join('\n\n') }],
        tools: [],
        maxTokens: 700,
        ...(signal === undefined ? {} : { signal }),
      })
      return response.text
    },
  }
}

/**
 * A turn the Hub started by itself, not a person's message: an XERXES Autopilot
 * wake-up (`autopilot`) or a Watch wake-up (`watch`). Both are Hub triggers for
 * the action rules; a `watch` turn only auto-runs where Autopilot is active.
 */
export interface SupervisorTurnTrigger {
  readonly kind: 'autopilot' | 'watch'
  /** Hub-authored wake text. A function is called only when the turn actually starts. */
  readonly text: string | (() => string)
  /** The one task this wake is about. Only actions on it may run without a Confirm tap. */
  readonly target?: { readonly workspaceId: string; readonly sessionId: string }
  /**
   * A scheduled check-in (an Autopilot check-in or a Watch review). Its posted update
   * always carries the Hub's own progress facts, whatever the model wrote.
   */
  readonly scheduled?: boolean
}

/** Default spend bound applied when the Hub wires the supervisor: tokens per 24-hour window. */
export const DEFAULT_SUPERVISOR_MAX_TOKENS_PER_WINDOW = 2_000_000

/** What a status read is about: the thread, the person, and the wake that started it. */
export interface SupervisorStatusInput {
  readonly threadId: string
  readonly requester: UserPrincipal
  readonly trigger?: 'autopilot' | 'watch'
  readonly target?: { readonly workspaceId: string; readonly sessionId: string }
}

/**
 * Observable Hub state for one requester, supplied by the Hub's projections and
 * its model-free watcher. It throws when the state cannot be read, so the runner
 * can say which check failed instead of inventing a status.
 */
export interface SupervisorStatusPort {
  read(input: SupervisorStatusInput): StatusSnapshot
}

export type SupervisorStop = 'completed' | 'tool_cap' | 'denied' | 'quota' | 'timeout' | 'cancelled' | 'model_error' | 'gone'

export interface SupervisorTurnResult {
  readonly stop: SupervisorStop
  readonly toolCalls: number
  readonly modelCalls: number
  readonly reply?: ThreadMessage
  readonly detail?: string
  /** True when a wake turn suppressed output quietly (`[SILENT_NOOP]` or empty non-scheduled wake). */
  readonly silentNoop?: boolean
}

export interface SupervisorStoppedInfo {
  readonly threadId: string
  readonly requester: string
  readonly stop: Exclude<SupervisorStop, 'completed' | 'cancelled' | 'gone'>
  readonly detail: string
}

export interface SupervisorRunnerOptions {
  readonly threads: SupervisorThreads
  readonly registry: ToolRegistry
  readonly slack?: SupervisorSlackPort
  readonly model: SupervisorModelPort
  /** The XERXES persona (agents/default/supervisor.md). */
  readonly persona: string
  readonly quotas?: Partial<SupervisorQuotas>
  readonly scopeReader: (threadId: string, requester: UserPrincipal) => SupervisorTurnState['reader']
  readonly notebookContext?: (threadId: string, requester: UserPrincipal) => string
  /**
   * Observable Hub state, used when the model returns no text: a wake posts a real
   * progress digest, a person's turn gets the state or a named failure. Absent, a
   * direct turn says what it could not read and a wake stays silent.
   */
  readonly status?: SupervisorStatusPort
  /** Runs after queue ownership is installed, before any context/model work. */
  readonly beforeTurn?: (input: Parameters<SupervisorRunner['enqueue']>[0]) => Promise<void>
  readonly clock?: () => number
  readonly onStopped?: (info: SupervisorStoppedInfo) => void
  readonly onError?: (error: unknown, context: string) => void
  /** When set, a turn whose model is unavailable waits here instead of failing. */
  readonly availability?: ModelAvailability
}

const CONTEXT_MESSAGES = 40
const TOOL_RESULT_CHARS = 60_000
/** Longest narration line streamed as a live step. */
const STEP_TEXT_CHARS = 400
const EMPTY_STATUS: StatusSnapshot = { tasks: [], attention: [] }

function clip(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, Math.max(0, max - 1))}…`
}

const STEP_LABELS: Readonly<Record<string, string>> = {
  workspace_list: 'Listing workspaces',
  tasks_list: 'Listing tasks',
  task_digest: 'Reading a task summary',
  task_tail: 'Reading a task’s latest steps',
  pending_interactions: 'Checking what tasks are waiting on',
  answer_question: 'Answering a question',
  answer_permission: 'Refusing a human-only permission request',
  task_start: 'Starting a task',
  task_steer: 'Steering a task',
  task_stop: 'Stopping a task',
  agent_message: 'Messaging an agent',
  goal_set: 'Setting a goal',
  model_set: 'Changing a task’s model',
  workspace_read: 'Reading a workspace file',
  workspace_write: 'Writing a workspace file',
  workspace_edit: 'Editing a workspace file',
  workspace_run: 'Running a workspace command',
  workspace_glob: 'Finding workspace files',
  workspace_grep: 'Searching workspace',
  swarm_launch: 'Launching a swarm worker',
  swarm_post: 'Posting to the swarm board',
  web_search: 'Searching the web',
  web_fetch: 'Fetching a web page',
  browser_action: 'Driving the browser',
  github_read: 'Reading GitHub',
  dot_spawn: 'Spawning a child Dot',
  dot_list: 'Listing child Dots',
  dot_control: 'Updating a child Dot',
  dot_memory: 'Updating Dot memory',
  dot_message: 'Messaging a child Dot',
  watch_create: 'Creating a world watcher',
  watch_list: 'Listing world watchers',
  watch_control: 'Updating a world watcher',
  inbox_post: 'Posting to inbox',
  briefing_generate: 'Composing executive briefing',
  notify_user: 'Sending a notice',
}

function safeUrlLabel(raw: unknown): { readonly host: string; readonly path: string } | undefined {
  if (typeof raw !== 'string') return undefined
  const trimmed = raw.trim()
  if (trimmed === '') return undefined
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return undefined
    const host = parsed.host
    if (!host) return undefined
    const pathname = parsed.pathname && parsed.pathname !== '/' ? clip(parsed.pathname, 32) : ''
    return { host, path: pathname }
  } catch {
    return undefined
  }
}

function shortPathLabel(raw: unknown, max = 48): string {
  if (typeof raw !== 'string') return ''
  const clean = redactString(raw.trim()).replace(/[\r\n\0]+/g, ' ')
  if (clean.length <= max) return clean
  return `…${clean.slice(-(max - 1))}`
}

/** A short human line for one supervisor tool call, shown live while the turn runs. */
export function supervisorStepLabel(name: string, args: Readonly<Record<string, unknown>>): string {
  const query = typeof args.query === 'string' ? clip(redactString(args.query.trim()), 60) : ''
  if (name === 'tasks_search') return query === '' ? 'Searching every task' : `Searching every task for “${query}”`
  if (name === 'task_search') return query === '' ? 'Searching a task' : `Searching a task for “${query}”`
  if (name === 'web_search') {
    const q = typeof args.query === 'string' ? clip(redactString(args.query.trim()), 48) : ''
    return q === '' ? 'Searching the web' : `Searching web: "${q}"`
  }
  if (name === 'web_fetch') {
    const target = safeUrlLabel(args.url)
    return target === undefined ? 'Fetching a web page' : `Fetching ${target.host}${target.path}`
  }
  if (name === 'github_read') {
    const view = typeof args.view === 'string' ? args.view.trim() : ''
    const repo = typeof args.repository === 'string' ? clip(redactString(args.repository.trim()), 60) : ''
    if (repo !== '') return view !== '' ? `GitHub ${repo} (${view})` : `GitHub ${repo}`
    return view !== '' ? `Reading GitHub (${view})` : 'Reading GitHub'
  }
  if (name === 'browser_action') {
    const action = typeof args.action === 'string' ? args.action.trim() : ''
    if (action === '') return 'Driving the browser'
    if (action === 'navigate') {
      const target = safeUrlLabel(args.url)
      return target === undefined ? 'Browser navigate' : `Browser navigate ${target.host}`
    }
    return `Browser ${action}`
  }
  if (name === 'workspace_read' || name === 'workspace_write' || name === 'workspace_edit') {
    const p = shortPathLabel(args.path, 48)
    const verb = name === 'workspace_read' ? 'Reading' : name === 'workspace_write' ? 'Writing' : 'Editing'
    return p === '' ? (STEP_LABELS[name] ?? `${verb} a workspace file`) : `${verb} ${p}`
  }
  if (name === 'workspace_glob') {
    const pattern = typeof args.pattern === 'string' ? clip(redactString(args.pattern.trim()), 48) : ''
    return pattern === '' ? 'Finding workspace files' : `Finding ${pattern}`
  }
  if (name === 'workspace_grep') {
    const q = typeof args.query === 'string' ? clip(redactString(args.query.trim()), 48) : ''
    return q === '' ? 'Searching workspace' : `Searching workspace for "${q}"`
  }
  if (name === 'workspace_run') {
    const cmd = typeof args.command === 'string' ? args.command.trim() : ''
    if (cmd !== '') return `Running ${clip(redactString(cmd), 36)}`
    const script = typeof args.script === 'string' ? args.script.trim() : ''
    if (script !== '') {
      const firstToken = script.split(/[\s|;&<>]+/)[0] ?? ''
      if (firstToken !== '') return `Running ${clip(redactString(firstToken), 36)}`
    }
    return 'Running a workspace command'
  }
  if (name === 'swarm_launch') {
    const worker = typeof args.name === 'string' ? clip(redactString(args.name.trim()), 24) : ''
    return worker === '' ? 'Launching a swarm worker' : `Launching swarm worker ${worker}`
  }
  if (name === 'task_start') {
    const runtime = typeof args.runtime === 'string' ? args.runtime.trim() : ''
    return runtime !== '' && runtime !== 'xerxes' ? `Starting ${clip(runtime, 24)} task` : 'Starting a task'
  }
  if (name === 'dot_spawn') {
    const dotName = typeof args.name === 'string' ? clip(redactString(args.name.trim()), 32) : ''
    return dotName === '' ? 'Spawning a child Dot' : `Spawning Dot ${dotName}`
  }
  if (name === 'dot_control') {
    const action = typeof args.action === 'string' ? args.action.trim() : ''
    return action === '' ? 'Updating a child Dot' : `Dot ${action}`
  }
  if (name === 'dot_message') {
    const dotId = typeof args.dot_id === 'string' ? clip(redactString(args.dot_id.trim()), 32) : ''
    return dotId === '' ? 'Messaging a child Dot' : `Messaging Dot ${dotId}`
  }
  if (name === 'watch_create') {
    const target = typeof args.target === 'string' ? clip(redactString(args.target.trim()), 40) : ''
    return target === '' ? 'Creating a world watcher' : `Watching ${target}`
  }
  return STEP_LABELS[name] ?? name.replaceAll('_', ' ')
}

function toChat(message: ThreadMessage): ChatMessage {
  // A reply written in a Hub wake turn may quote task text: it comes back fenced.
  if (message.role === 'xerxes') {
    return { role: 'assistant', content: message.origin === 'wake' ? fenceUntrusted('earlier_wake_reply', message.text) : message.text }
  }
  if (message.role === 'system') return { role: 'user', content: fenceUntrusted('thread_notice', message.text) }
  return { role: 'user', content: `${message.authorName ?? 'Someone'}${message.source === 'voice' ? ' (spoken)' : ''}: ${message.text}` }
}

export class SupervisorRunner {
  readonly quotas: SupervisorQuotas
  private readonly clock: () => number
  private readonly tails = new Map<string, Promise<unknown>>()
  private readonly active = new Map<string, AbortController>()
  /** The person's message the running turn on each thread answers (unset for Hub wake turns). */
  private readonly replyTo = new Map<string, string>()
  private usage = { windowStart: 0, tokens: 0, costUsd: 0, calls: 0 }
  private closed = false

  constructor(private readonly options: SupervisorRunnerOptions) {
    this.clock = options.clock ?? Date.now
    const merged = { ...DEFAULT_SUPERVISOR_QUOTAS, ...options.quotas }
    this.quotas = { ...merged, turnIdleMs: normalizeIdleMs(options.quotas?.turnIdleMs) }
    // The ceiling is checked here, not left to the caller: a registry with a forbidden or extra tool never runs.
    const names = options.registry.definitions().map(definition => definition.function.name)
    assertSupervisorToolCeiling(names)
    const coreSize = SUPERVISOR_TOOLS.size - ABILITY_SPECS.length
    const includesAbilities = ABILITY_SPECS.some(spec => names.includes(spec.providerName))
    if (names.length !== (includesAbilities ? SUPERVISOR_TOOLS.size : coreSize)) throw new Error('the supervisor registry must hold exactly its configured supervisor tools')
    if (this.quotas.maxCostUsdPerWindow !== undefined && !options.model.reportsCost) {
      throw new Error('a cost quota needs a model port that reports cost; unknown cost is never counted as zero')
    }
    if (options.persona.trim() === '') throw new Error('the supervisor persona prompt is empty')
    this.usage.windowStart = this.clock()
  }

  usageSnapshot(): { readonly tokens: number; readonly costUsd: number; readonly calls: number; readonly windowStart: string } {
    this.rollWindow()
    return { tokens: this.usage.tokens, costUsd: this.usage.costUsd, calls: this.usage.calls, windowStart: new Date(this.usage.windowStart).toISOString() }
  }

  busy(threadId: string): boolean {
    return this.tails.has(threadId)
  }

  /** Stop for good: queued turns never start and every running turn is cancelled. */
  shutdown(): void {
    this.closed = true
    for (const controller of this.active.values()) controller.abort(new Error('cancelled'))
  }

  /** Cancel the turn running on this thread. Background agents are not touched. */
  cancel(threadId: string): boolean {
    const controller = this.active.get(threadId)
    if (!controller) return false
    controller.abort(new Error('cancelled'))
    return true
  }

  /**
   * Queue one turn behind any turn already running on the thread. Never rejects.
   * `trigger` marks a Hub-started XERXES Autopilot turn: its Hub-authored text is
   * the last message of the turn, and the requester is the enabling owner.
   */
  enqueue(input: {
    readonly threadId: string
    readonly requester: UserPrincipal
    readonly trigger?: SupervisorTurnTrigger
    readonly causalMessageId?: string
    readonly systemAddendum?: string
  }): Promise<SupervisorTurnResult> {
    const previous = this.tails.get(input.threadId) ?? Promise.resolve()
    const start = (): Promise<SupervisorTurnResult> => (this.closed
      ? Promise.resolve({ stop: 'cancelled', toolCalls: 0, modelCalls: 0 })
      : this.run(input))
    const next = previous.then(start, start)
    const tail = next.then(() => undefined, () => undefined)
    this.tails.set(input.threadId, tail)
    void tail.then(() => { if (this.tails.get(input.threadId) === tail) this.tails.delete(input.threadId) })
    return next
  }

  private rollWindow(): void {
    const now = this.clock()
    if (now - this.usage.windowStart >= this.quotas.windowMs) this.usage = { windowStart: now, tokens: 0, costUsd: 0, calls: 0 }
  }

  private exhausted(turnTokens: number, modelCalls: number): string | undefined {
    this.rollWindow()
    const q = this.quotas
    if (modelCalls >= q.maxModelCallsPerTurn) return 'it used all the model calls allowed in one turn'
    if (turnTokens >= q.maxTokensPerTurn) return 'it used all the tokens allowed in one turn'
    if (q.maxTokensPerWindow !== undefined && this.usage.tokens >= q.maxTokensPerWindow) return 'the token quota for this period is used up'
    if (q.maxCostUsdPerWindow !== undefined && this.usage.costUsd >= q.maxCostUsdPerWindow) return 'the spending quota for this period is used up'
    return undefined
  }

  private finishWith(
    threadId: string, requester: UserPrincipal, stop: SupervisorStop, counts: { toolCalls: number; modelCalls: number }, detail?: string,
  ): SupervisorTurnResult {
    const { threads } = this.options
    if (stop !== 'completed' && stop !== 'cancelled' && stop !== 'gone' && detail !== undefined) {
      // Carry the person's message this turn answered, so a phone call matches the failure to its own submission.
      const causal = this.replyTo.get(threadId)
      const { message } = threads.append({ threadId, role: 'system', text: `XERXES stopped: ${detail}`, ...(causal === undefined ? {} : { causalMessageId: causal }) })
      threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
      try {
        this.options.onStopped?.({ threadId, requester: requester.id, stop, detail })
      } catch (error) {
        this.options.onError?.(error, 'supervisor stop notice')
      }
    }
    return { stop, ...counts, ...(detail === undefined ? {} : { detail }) }
  }

  private async run(input: {
    readonly threadId: string
    readonly requester: UserPrincipal
    readonly trigger?: SupervisorTurnTrigger
    readonly causalMessageId?: string
    readonly systemAddendum?: string
  }): Promise<SupervisorTurnResult> {
    const { threads, registry, model } = this.options
    const { threadId, requester } = input
    const counts = { toolCalls: 0, modelCalls: 0 }
    const thread = threads.get(threadId)
    if (!thread) return this.finishWith(threadId, requester, 'gone', counts)

    const controller = new AbortController()
    this.active.set(threadId, controller)
    // No wall-clock cap: the turn ends only after real silence, or when the owner stops it.
    const watchdog = startIdleWatchdog(controller, this.quotas.turnIdleMs)
    threads.setWorking(threadId, true)
    let captureSink: CaptureTurnSink | undefined
    const captureRoute = model.captures
    try {
      try { await this.options.beforeTurn?.(input) } catch {
        if (this.closed || controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
        return this.finishWith(threadId, requester, 'quota', counts, 'superagent admission is paused, killed or over its daily budget')
      }
      if (this.closed || controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
      const stored = threads.messagesFor(threadId, requester.id, CONTEXT_MESSAGES)
      captureSink = captureRoute?.createSink({ threadId, requester })
      const state: SupervisorTurnState = {
        ...(captureSink === undefined || captureRoute === undefined ? {} : { captures: { sink: captureSink, source: captureRoute.source } }),
        threadId, requester, reader: this.options.scopeReader(threadId, requester), denial: undefined,
        ...(input.trigger === undefined ? {} : { trigger: input.trigger.kind }),
        ...(input.trigger?.target === undefined ? {} : { target: input.trigger.target }),
        // Autopilot runs the requester's own actions only when nobody else spoke in this context window,
        // and no reply from a wake turn (which may quote task text) is in it either.
        // Only another person's message counts: the owner's own agent acts for the owner without cards.
        othersInContext: stored.some(message => message.role === 'user' && message.authorId !== requester.id),
        ...(input.trigger === undefined && input.causalMessageId !== undefined ? { causalMessageId: input.causalMessageId } : {}),
      }
      // If this user message was submitted while an earlier turn was still in flight,
      // the earlier turn's assistant reply was appended AFTER causalMessageId in SQLite.
      // Move causalMessageId to the end so providers that reject trailing assistant
      // prefill (OpenRouter/Mistral, Gemini) receive a valid user-ending transcript.
      const ordered = (() => {
        if (input.trigger !== undefined || input.causalMessageId === undefined) return stored
        const causalIdx = stored.findIndex(message => message.id === input.causalMessageId && message.role === 'user')
        if (causalIdx < 0 || causalIdx === stored.length - 1) return stored
        return [...stored.slice(0, causalIdx), ...stored.slice(causalIdx + 1), stored[causalIdx]!]
      })()
      const messages: ChatMessage[] = ordered.map(toChat)
      const notebook = this.options.notebookContext?.(threadId, requester)
      if (notebook) messages.push({ role: 'user', content: notebook })
      // Hub-authored wake text; anything copied from a task inside it is already fenced.
      if (input.trigger !== undefined) {
        let text: string
        try {
          text = typeof input.trigger.text === 'function' ? input.trigger.text() : input.trigger.text
        } catch (error) {
          this.options.onError?.(error, 'supervisor wake text')
          return this.finishWith(threadId, requester, 'model_error', counts, 'the Hub could not build the wake-up message')
        }
        messages.push({ role: 'user', content: text })
      }
      // The person's message this turn answers; voice uses it to match a reply to its submission.
      const inReplyTo = input.trigger === undefined
        ? input.causalMessageId ?? stored.filter(message => message.role === 'user').at(-1)?.id
        : undefined
      if (inReplyTo === undefined) this.replyTo.delete(threadId)
      else this.replyTo.set(threadId, inReplyTo)
      const slack = this.options.slack
      const isPrivateSlackTurn = (): boolean => slack !== undefined && input.trigger === undefined && requester.hubOwner
        && state.othersInContext === false && !threadId.startsWith(AUTOPILOT_THREAD_PREFIX)
        && input.causalMessageId !== undefined && stored.some(message => message.id === input.causalMessageId && message.role === 'user' && message.authorId === requester.id)
        && threads.get(threadId)?.kind === 'private' && thread.ownerId === requester.id && slack.isOwner(requester.id)
      const slackTools = slack !== undefined && isPrivateSlackTurn() ? createPrivateSlackTools(slack) : undefined
      const tools = [...registry.definitions(), ...(slackTools?.definitions() ?? [])]
      let turnTokens = 0
      // Steps go only to the person this turn answers: tool arguments can name
      // tasks other people may not read. Keep a bounded copy with that same
      // audience so reopening the thread can show the finished turn's work.
      const turnId = `turn-${this.clock().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
      let stepSeq = 0
      let waitingNoticed = false
      const step = (payload: SupervisorStepDraft): void => {
        const record = { turnId, at: new Date(this.clock()).toISOString(), ...payload }
        threads.recordStep(threadId, record, [requester.id])
        threads.emit(threadId, 'supervisor.thread_event', { step: stepToWire(record) }, [requester.id])
      }

      const systemPrompt = input.systemAddendum !== undefined && input.systemAddendum.trim() !== ''
        ? `${this.options.persona}\n\n${input.systemAddendum.trim()}`
        : this.options.persona

      for (;;) {
        if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
        const reason = this.exhausted(turnTokens, counts.modelCalls)
        if (reason !== undefined) return this.finishWith(threadId, requester, 'quota', counts, reason)

        let response: Awaited<ReturnType<SupervisorModelPort['complete']>>
        counts.modelCalls += 1
        try {
          if (captureSink !== undefined && captureRoute !== undefined) messages.push(...captureSink.drain(captureRoute.destination))
          watchdog.touch()
          response = await model.complete({ system: systemPrompt, messages, tools, maxTokens: this.quotas.maxOutputTokens, signal: controller.signal })
          watchdog.touch()
        } catch (error) {
          if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
          const availability = this.options.availability
          if (error instanceof ModelUnavailableError && availability !== undefined) {
            // Never drop the person's message or the wake: keep the turn (later ones stay queued
            // behind it), say so once, and retry when a machine offering the model is back.
            if (!waitingNoticed) {
              waitingNoticed = true
              const { message } = threads.append({ threadId, role: 'system', text: `XERXES is waiting for its model: ${clip(error.message, 200)} Your request is queued and will run when a machine offering the model is back online.` })
              threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
            }
            counts.modelCalls -= 1
            try { await availability.wait(controller.signal) } catch {
              return this.aborted(controller, threadId, requester, counts)
            }
            watchdog.touch()
            continue
          }
          this.options.onError?.(error, 'supervisor model')
          return this.finishWith(threadId, requester, 'model_error', counts, `it could not reach its model (${clip(error instanceof Error ? error.message : String(error), 160)})`)
        }
        // A model that ignored the abort (or a shutdown during the call) must not act on its answer.
        if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
        this.usage.calls += 1
        if (response.usage !== undefined) {
          const tokens = Math.max(0, response.usage.inputTokens) + Math.max(0, response.usage.outputTokens)
          this.usage.tokens += tokens
          turnTokens += tokens
          if (response.usage.costUsd !== undefined) this.usage.costUsd += Math.max(0, response.usage.costUsd)
        }

        if (response.toolCalls.length === 0) {
          const rawTrimmed = response.text.trim()
          const isSilentNoopMarker = /^\[SILENT_NOOP\](?:\s|$|:|-)/i.test(rawTrimmed)
          if (input.trigger !== undefined && isSilentNoopMarker) {
            return { stop: 'completed', silentNoop: true, ...counts }
          }
          const said = clip(rawTrimmed, MAX_MESSAGE_CHARS)
          // An empty model reply is never turned into filler: the Hub reports what it can
          // observe, or says which check failed. A wake with nothing observable stays silent.
          // A scheduled check-in always carries the facts: the owner wants to see motion.
          const wantsFacts = said === '' || input.trigger?.scheduled === true
          const facts = wantsFacts ? this.statusDigest(threadId, requester, input.trigger) : undefined
          const text = said === '' ? facts : facts === undefined ? said : `${said}\n\n${facts}`
          if (text === undefined) {
            return { stop: 'completed', ...(input.trigger !== undefined ? { silentNoop: true } : {}), ...counts }
          }
          // A Hub-authored digest may quote task titles, so it gets the same `wake`
          // origin as a wake reply: later turns see its text fenced as untrusted.
          const hubAuthored = said === ''
          const { message } = threads.append({
            threadId, role: 'xerxes', text,
            ...(inReplyTo === undefined ? {} : { causalMessageId: inReplyTo }),
            ...(input.trigger === undefined && !hubAuthored ? {} : { origin: 'wake' as const }),
          })
          threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
          threads.publishReply(threadId, { id: message.id, text: message.text, ...(inReplyTo === undefined ? {} : { inReplyTo }) })
          return { stop: 'completed', ...counts, reply: message }
        }

        messages.push({ role: 'assistant', content: response.text, tool_calls: response.toolCalls })
        const said = response.text.trim()
        if (said !== '') step({ id: `${turnId}-${(stepSeq += 1)}`, kind: 'say', text: clip(said, STEP_TEXT_CHARS), state: 'done' })
        for (const call of response.toolCalls) {
          if (counts.toolCalls >= this.quotas.maxToolCallsPerTurn) {
            return this.finishWith(threadId, requester, 'tool_cap', counts, `it reached the limit of ${this.quotas.maxToolCallsPerTurn} tool calls in one turn`)
          }
          counts.toolCalls += 1
          const stepId = `${turnId}-${(stepSeq += 1)}`
          const label = supervisorStepLabel(call.function.name, call.function.arguments)
          step({ id: stepId, kind: 'tool', tool: call.function.name, text: label, state: 'running' })
          let content: string
          let failed = false
          watchdog.touch()
          try {
            if (call.function.name === SLACK_LIST_TOOL || call.function.name === SLACK_PREPARE_TOOL) {
              if (slackTools === undefined || !isPrivateSlackTurn()) {
                state.denial = 'Slack tools require a private turn from the current Hub owner.'
                throw new Error(state.denial)
              }
              content = await slackTools.execute(call, { metadata: { slackOwner: requester.id, slackCausalId: input.causalMessageId } }, controller.signal)
            } else {
              content = await registry.execute(call, { metadata: { [TURN_METADATA_KEY]: state } }, controller.signal)
            }
            watchdog.touch()
          } catch (error) {
            if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
            failed = true
            content = error instanceof Error ? error.message : String(error)
          }
          if (this.closed || controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
          step({ id: stepId, kind: 'tool', tool: call.function.name, text: label, state: failed ? 'error' : 'done' })
          messages.push({
            role: 'tool', name: call.function.name, tool_call_id: call.id,
            content: fenceUntrusted(`tool_result.${call.function.name}`, clip(content, TOOL_RESULT_CHARS)),
            ...(failed ? { is_error: true } : {}),
          })
          if (state.denial !== undefined) return this.finishWith(threadId, requester, 'denied', counts, state.denial)
        }
      }
    } finally {
      captureSink?.close()
      watchdog.stop()
      this.active.delete(threadId)
      this.replyTo.delete(threadId)
      // After shutdown the database may already be closed; there is nobody left to tell.
      if (!this.closed) threads.setWorking(threadId, false)
    }
  }

  /**
   * The Hub's own account of what it can observe, used when the model returned no
   * text. A wake with nothing observable returns `undefined`, so no filler is
   * posted; a person's turn always gets the state or the real failure.
   */
  private statusDigest(threadId: string, requester: UserPrincipal, trigger: SupervisorTurnTrigger | undefined): string | undefined {
    const direct = trigger === undefined
    const status = this.options.status
    if (status === undefined) {
      if (!direct) return undefined
      return formatSupervisorStatus({
        snapshot: EMPTY_STATUS, now: this.clock(), mode: 'direct', failure: 'this Hub cannot report its live task state',
      })
    }
    let snapshot: StatusSnapshot
    try {
      snapshot = status.read({
        threadId, requester,
        ...(trigger === undefined ? {} : { trigger: trigger.kind }),
        ...(trigger?.target === undefined ? {} : { target: trigger.target }),
      })
    } catch (error) {
      this.options.onError?.(error, 'supervisor status')
      if (!direct) return undefined
      return formatSupervisorStatus({
        snapshot: EMPTY_STATUS, now: this.clock(), mode: 'direct',
        failure: clip(error instanceof Error ? error.message : String(error), 200),
      })
    }
    return formatSupervisorStatus({
      snapshot, now: this.clock(), mode: direct ? 'direct' : 'wake',
      ...(trigger?.target === undefined ? {} : { focus: trigger.target }),
    })
  }

  private aborted(controller: AbortController, threadId: string, requester: UserPrincipal, counts: { toolCalls: number; modelCalls: number }): SupervisorTurnResult {
    const reason = controller.signal.reason
    if (reason instanceof IdleTimeoutError) {
      return this.finishWith(threadId, requester, 'timeout', counts, `${reason.message}; the turn was idle, not just long`)
    }
    return this.finishWith(threadId, requester, 'cancelled', counts)
  }
}
