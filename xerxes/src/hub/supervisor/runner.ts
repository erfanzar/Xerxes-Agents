// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { conversationalOnly } from '../../client/voiceIntent.js'

import { estimateContextTokens } from '../../context/windowUsage.js'
import { FunctionExecutionError } from '../../core/errors.js'
import type { ToolRegistry } from '../../executors/toolRegistry.js'
import { completeLlm, type LlmClient } from '../../llms/client.js'
import { redactCredentials } from '../../security/promptScanner.js'
import { redactString } from '../../security/redact.js'
import { HubProtocolError } from '../protocol.js'
import type { ChatMessage } from '../../types/messages.js'
import type { ToolCall, ToolDefinition } from '../../types/toolCalls.js'
import type { CaptureDestination, CaptureSource, CaptureTurnSink } from './abilities/captureSink.js'
import { ABILITY_SPECS } from './abilities/catalog.js'
import { DailyLimitError } from './abilities/control.js'
import type { MediaTurn } from './abilities/localMedia.js'
import { PRIVATE_MEMORY_TOOLS, type OwnerRecall } from './abilities/ownerRecall.js'
import { clipText } from './audit.js'
import { DIGEST_SYSTEM_PROMPT, fenceUntrusted, formatSupervisorStatus, type DigestSummarizer, type DigestSummaryInput, type StatusSnapshot } from './digests.js'
import { createDelegationTracker } from './delegation.js'
import { DEFAULT_TURN_IDLE_MS, IdleTimeoutError, normalizeIdleMs, startIdleWatchdog } from './idleWatchdog.js'
import { fitMediaMessages } from './mediaRequest.js'
import { ModelUnavailableError, type ModelAvailability } from './modelAvailability.js'
import { SUPERVISOR_TOOLS, assertSupervisorToolCeiling, supervisorToolByProviderName } from './schemas.js'
import { SLACK_LIST_TOOL, SLACK_PREPARE_TOOL, createPrivateSlackTools, type SupervisorSlackPort } from './slackTools.js'
import { AUTOPILOT_THREAD_PREFIX, MAX_MESSAGE_CHARS, messageToWire, stepToWire, type SupervisorStepDraft, type SupervisorThreads, type ThreadMessage, type UserPrincipal } from './threads.js'
import { TURN_METADATA_KEY, type SupervisorTurnState } from './tools.js'

export const HARD_MAX_TOOL_CALLS_PER_TURN = Number.POSITIVE_INFINITY
export const DEFAULT_SUPERVISOR_MAX_TOKENS_PER_WINDOW = 2_000_000

export interface SupervisorQuotas {
  readonly maxToolCallsPerTurn: number; readonly maxModelCallsPerTurn: number; readonly maxTokensPerTurn: number
  readonly maxOutputTokens: number; readonly turnIdleMs: number; readonly windowMs: number
  readonly maxTokensPerWindow?: number; readonly maxCostUsdPerWindow?: number
}

export const DEFAULT_SUPERVISOR_QUOTAS: SupervisorQuotas = Object.freeze({
  maxToolCallsPerTurn: Number.POSITIVE_INFINITY, maxModelCallsPerTurn: Number.POSITIVE_INFINITY, maxTokensPerTurn: Number.POSITIVE_INFINITY,
  maxOutputTokens: 8_192, turnIdleMs: DEFAULT_TURN_IDLE_MS, windowMs: 24 * 60 * 60 * 1000,
})

export interface SupervisorModelUsage { readonly inputTokens: number; readonly outputTokens: number; readonly costUsd?: number }
export interface SupervisorModelRequest {
  readonly media?: Pick<MediaTurn, 'authorizeImages'>
  readonly onText?: (text: string) => void
  readonly system: string; readonly messages: readonly ChatMessage[]; readonly tools: readonly ToolDefinition[]
  readonly maxTokens: number; readonly signal?: AbortSignal
}
export interface SupervisorModelResponse {
  readonly text: string; readonly toolCalls: readonly ToolCall[]; readonly usage?: SupervisorModelUsage
  /** Why the provider ended the reply, when it said. */
  readonly finishReason?: string
  /** The provider's own explanation when it declined the request. */
  readonly refusal?: string
  /** The model that answered after the chosen one declined. */
  readonly answeredBy?: string
}
export interface SupervisorModelPort {
  readonly id: string; readonly reportsCost: boolean
  readonly createMediaTurn?: (input: { readonly threadId: string; readonly owner: string; readonly ownerText?: string }) => MediaTurn
  readonly captures?: {
    readonly destination: CaptureDestination
    readonly createSink: (input: { readonly threadId: string; readonly requester: UserPrincipal }) => CaptureTurnSink
    readonly source: (workspace: string, viewId: string) => CaptureSource
  } | undefined
  /** What a call may use. `estimated` means a guess that the reported use replaces, not a promised upper bound. */
  quote?(request: SupervisorModelRequest): { readonly tokens?: number; readonly usd?: number; readonly estimated?: boolean }
  complete(request: SupervisorModelRequest): Promise<SupervisorModelResponse>
}

/** Roughly what a request sends, for a limit that is corrected once the provider reports real use. */
export const estimateRequestTokens = (request: SupervisorModelRequest, model: string): number =>
  Math.ceil(estimateContextTokens(request.messages.map(m => ({ ...m })), { model, systemPrompt: request.system, toolSchemas: request.tools.map(t => ({ ...t })) }))

export function createLlmModelPort(client: LlmClient, model: string, options: { readonly timeoutMs?: number; readonly captures?: SupervisorModelPort['captures'] } = {}): SupervisorModelPort {
  return {
    id: model, reportsCost: false, ...(options.captures === undefined ? {} : { captures: options.captures }),
    async complete(request) {
      const c = await completeLlm(client, {
        model, messages: [{ role: 'system', content: request.system }, ...request.messages], maxTokens: request.maxTokens,
        temperature: 0, querySource: 'classification', ...(request.tools.length === 0 ? {} : { tools: request.tools }),
      }, request.signal, { ...(options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs }), ...(request.onText ? { onText: request.onText } : {}) })
      return {
        text: c.content, toolCalls: c.toolCalls, ...(c.usage === undefined ? {} : { usage: { inputTokens: c.usage.inputTokens, outputTokens: c.usage.outputTokens } }),
        ...(c.finishReason === undefined ? {} : { finishReason: c.finishReason }),
        ...(c.declined?.explanation === undefined ? {} : { refusal: c.declined.explanation }),
        ...(c.answeredBy === undefined ? {} : { answeredBy: c.answeredBy }),
      }
    },
  }
}

export function createModelDigestSummarizer(model: SupervisorModelPort, promptVersion = 'v1'): DigestSummarizer {
  return {
    get version() { return `${model.id}:${promptVersion}` },
    async summarize(input: DigestSummaryInput, signal?: AbortSignal): Promise<string> {
      const parts = [
        fenceUntrusted('task_facts', JSON.stringify(input.facts)),
        input.previousSummary === undefined ? 'There is no previous summary.' : `Previous summary:\n${fenceUntrusted('previous_summary', input.previousSummary)}`,
        `New events${input.skippedEvents > 0 ? ` (${input.skippedEvents} older ones were left out)` : ''}:\n${fenceUntrusted('task_events', input.eventsText)}`,
        'Write the updated digest now.',
      ]
      return (await model.complete({ system: DIGEST_SYSTEM_PROMPT, messages: [{ role: 'user', content: parts.join('\n\n') }], tools: [], maxTokens: 700, ...(signal === undefined ? {} : { signal }) })).text
    },
  }
}

export interface SupervisorTurnTrigger {
  readonly planReview?: SupervisorTurnState['planReview']
  readonly questionReview?: SupervisorTurnState['questionReview']; readonly wake?: SupervisorTurnState['wake']
  readonly kind: 'autopilot' | 'watch'; readonly text: string | (() => string)
  readonly target?: SupervisorTurnState['target']; readonly scheduled?: boolean
}
export interface SupervisorStatusInput {
  readonly threadId: string; readonly requester: UserPrincipal; readonly trigger?: 'autopilot' | 'watch'
  readonly target?: { readonly workspaceId: string; readonly sessionId: string }
}
export interface SupervisorStatusPort { read(input: SupervisorStatusInput): StatusSnapshot }
export type SupervisorStop = 'completed' | 'tool_cap' | 'denied' | 'quota' | 'timeout' | 'cancelled' | 'model_error' | 'gone'
export interface SupervisorTurnResult {
  readonly stop: SupervisorStop; readonly toolCalls: number; readonly modelCalls: number
  readonly reply?: ThreadMessage; readonly detail?: string; readonly silentNoop?: boolean
  /** Why a background check was not really done, although its turn ended normally. */
  readonly fault?: TurnFault
}
/** `lasting` means the next run will probably fail the same way. An unreachable computer is not lasting. */
export interface TurnFault { readonly reason: string; readonly lasting: boolean }
export interface SupervisorStoppedInfo { readonly threadId: string; readonly requester: string; readonly stop: Exclude<SupervisorStop, 'completed' | 'cancelled' | 'gone'>; readonly detail: string }

export interface SupervisorRunnerOptions {
  readonly recall?: OwnerRecall
  readonly threads: SupervisorThreads; readonly registry: ToolRegistry; readonly slack?: SupervisorSlackPort
  readonly model: SupervisorModelPort; readonly persona: string; readonly quotas?: Partial<SupervisorQuotas>
  readonly scopeReader: (threadId: string, requester: UserPrincipal) => SupervisorTurnState['reader']
  readonly notebookContext?: (threadId: string, requester: UserPrincipal) => string
  readonly status?: SupervisorStatusPort
  readonly localVoice?: (messageId: string, requester: UserPrincipal, text: string) => SupervisorVoiceTurn
  readonly beforeTurn?: (input: Parameters<SupervisorRunner['enqueue']>[0]) => Promise<void>
  readonly clock?: () => number; readonly onStopped?: (info: SupervisorStoppedInfo) => void
  /** The IANA zone of the computer this runs on. When set, every turn is told the current date and time. */
  readonly timeZone?: () => string
  readonly onError?: (error: unknown, context: string) => void; readonly availability?: ModelAvailability
}

const CONTEXT_MESSAGES = 40, TOOL_RESULT_CHARS = 60_000, STEP_TEXT_CHARS = 400
const EMPTY_STATUS: StatusSnapshot = { tasks: [], attention: [] }
const INCOMPLETE_NOTE = '\n\n_This reply is incomplete: the model stopped before finishing it._'
const CUT_OFF_REASONS: ReadonlySet<string> = new Set(['length', 'max_tokens', 'incomplete'])
const DECLINED_REASONS: ReadonlySet<string> = new Set(['refusal', 'sensitive', 'content_filter', 'safety'])

/** Whether a reply without tool calls failed. `needsText` is false when saying nothing is a valid outcome. */
function replyFault(response: SupervisorModelResponse, needsText: boolean): 'declined' | 'cut_off' | 'empty' | undefined {
  const reason = response.finishReason?.toLowerCase() ?? ''
  if (DECLINED_REASONS.has(reason)) return 'declined'
  if (CUT_OFF_REASONS.has(reason)) return 'cut_off'
  return needsText && response.text.trim() === '' ? 'empty' : undefined
}

const isMissing = (error: unknown): boolean => error instanceof FunctionExecutionError && error.cause instanceof HubProtocolError && error.cause.code === 'not_found'

/** These show what exists, or saved history that outlives its task. Reading them does not mean the thing being checked could be read. */
const LISTING_TOOLS: ReadonlySet<string> = new Set([
  'workspace_list', 'tasks_list', 'tasks_search', 'task_search', 'task_records', 'pending_interactions', 'schedule_list', 'wakeups_list', 'notebook_list',
  'memory_search', 'todo_read', 'dot_list', 'watch_list', 'channel_list', 'runtime_inventory',
])

const STEP_LABELS: Readonly<Record<string, string>> = {
  owner_message_search: 'Looking up earlier messages', memory_put: 'Saving a memory',
  view_image: 'Viewing an image', view_video: 'Viewing video frames',
  workspace_list: 'Listing workspaces', tasks_list: 'Listing tasks', task_digest: 'Reading a task summary',
  task_tail: 'Reading a task’s latest steps', pending_interactions: 'Checking what tasks are waiting on',
  answer_question: 'Answering a question', answer_plan: 'Reviewing a plan', answer_permission: 'Refusing a human-only permission request',
  task_start: 'Starting a task', task_steer: 'Steering a task', task_stop: 'Stopping a task',
  agent_message: 'Messaging an agent', goal_set: 'Setting a goal', model_set: 'Changing a task’s model',
  workspace_read: 'Reading a workspace file', workspace_write: 'Writing a workspace file', workspace_edit: 'Editing a workspace file',
  workspace_run: 'Running a workspace command', workspace_glob: 'Finding workspace files', workspace_grep: 'Searching workspace',
  swarm_launch: 'Launching a swarm worker', swarm_post: 'Posting to the swarm board',
  web_search: 'Searching the web', web_fetch: 'Fetching a web page', browser_action: 'Driving the browser', github_read: 'Reading GitHub',
  dot_spawn: 'Creating a Satrap', dot_list: 'Listing Satraps', dot_control: 'Updating a Satrap',
  dot_memory: 'Updating Satrap memory', dot_message: 'Messaging a Satrap',
  watch_create: 'Creating a world watcher', watch_list: 'Listing world watchers', watch_control: 'Updating a world watcher',
  inbox_post: 'Posting to inbox', briefing_generate: 'Composing executive briefing', notify_user: 'Sending a notice',
  todo_read: 'Reading the to-do list', todo_write: 'Updating the to-do list',
}

// Setup words and variable assignments say nothing about what a script does.
const SCRIPT_PREAMBLE = new Set(['echo', 'printf', 'cd', 'set', 'export', 'unset', 'local', 'declare', 'trap', 'true', ':', 'for', 'while', 'until', 'if', 'case', '{'])
const SATRAP_VERBS = new Map([['pause', 'Pausing'], ['resume', 'Resuming'], ['retire', 'Retiring'], ['wake_now', 'Waking'], ['checkpoint', 'Checkpointing']])

function safeUrlLabel(raw: unknown): { readonly host: string; readonly path: string } | undefined {
  if (typeof raw !== 'string' || !raw.trim()) return undefined
  try {
    const u = new URL(raw.trim())
    if ((u.protocol !== 'http:' && u.protocol !== 'https:') || !u.host) return undefined
    return { host: u.host, path: u.pathname && u.pathname !== '/' ? clipText(u.pathname, 32) : '' }
  } catch { return undefined }
}

const cleanArg = (raw: unknown, max: number): string => (typeof raw === 'string' && raw.trim() ? clipText(redactString(raw.trim()), max) : '')
const rawTrim = (raw: unknown): string => (typeof raw === 'string' ? raw.trim() : '')
const shortPath = (raw: unknown, max = 48): string => {
  if (typeof raw !== 'string') return ''
  const c = redactString(raw.trim()).replace(/[\r\n\0]+/g, ' ')
  return c.length <= max ? c : `…${c.slice(-(max - 1))}`
}

const STEP_FORMATTERS: Readonly<Record<string, (args: Readonly<Record<string, unknown>>) => string | undefined>> = {
  tasks_search: a => { const q = cleanArg(a.query, 60); return q ? `Searching every task for “${q}”` : 'Searching every task' },
  task_search: a => { const q = cleanArg(a.query, 60); return q ? `Searching a task for “${q}”` : 'Searching a task' },
  web_search: a => { const q = cleanArg(a.query, 48); return q ? `Searching web: "${q}"` : undefined },
  web_fetch: a => { const t = safeUrlLabel(a.url); return t ? `Fetching ${t.host}${t.path}` : undefined },
  github_read: a => {
    const view = rawTrim(a.view), repo = cleanArg(a.repository, 60)
    return repo ? (view ? `GitHub ${repo} (${view})` : `GitHub ${repo}`) : (view ? `Reading GitHub (${view})` : undefined)
  },
  browser_action: a => {
    const act = rawTrim(a.action)
    if (!act) return undefined
    if (act === 'navigate') { const t = safeUrlLabel(a.url); return t ? `Browser navigate ${t.host}` : 'Browser navigate' }
    return `Browser ${act}`
  },
  workspace_read: a => { const p = shortPath(a.path); return p ? `Reading ${p}` : undefined },
  workspace_write: a => { const p = shortPath(a.path); return p ? `Writing ${p}` : undefined },
  workspace_edit: a => { const p = shortPath(a.path); return p ? `Editing ${p}` : undefined },
  workspace_glob: a => { const p = cleanArg(a.pattern, 48); return p ? `Finding ${p}` : undefined },
  workspace_grep: a => { const q = cleanArg(a.query, 48); return q ? `Searching workspace for "${q}"` : undefined },
  workspace_run: a => {
    const cmd = rawTrim(a.command)
    if (cmd) return `Running ${clipText(redactString(cmd), 36)}`
    const tok = rawTrim(a.script).split(/[\s|;&<>]+/)[0] ?? ''
    if (!tok) return undefined
    return SCRIPT_PREAMBLE.has(tok) || /^\w+=|^[({]/.test(tok) ? 'Running a workspace script' : `Running ${clipText(redactString(tok), 36)}`
  },
  swarm_launch: a => { const w = cleanArg(a.name, 24); return w ? `Launching swarm worker ${w}` : undefined },
  task_start: a => { const rt = rawTrim(a.runtime); return rt && rt !== 'xerxes' ? `Starting ${clipText(rt, 24)} task` : undefined },
  dot_spawn: a => { const n = cleanArg(a.name, 32); return n ? `Creating Satrap ${n}` : undefined },
  // Only known actions become labels; anything else falls back to the generic label.
  dot_control: a => { const verb = SATRAP_VERBS.get(rawTrim(a.action)); return verb ? `${verb} a Satrap` : undefined },
  dot_message: a => { const id = cleanArg(a.dot_id, 32); return id ? `Messaging Satrap ${id}` : undefined },
  watch_create: a => { const t = cleanArg(a.target, 40); return t ? `Watching ${t}` : undefined },
}

export function supervisorStepLabel(name: string, args: Readonly<Record<string, unknown>>): string {
  return STEP_FORMATTERS[name]?.(args) ?? STEP_LABELS[name] ?? name.replaceAll('_', ' ')
}

/** Sent with the turn and never saved. In the system prompt it would change every minute and defeat prompt caching. */
function turnTimeNote(at: number, timeZone: string): string {
  const day = new Intl.DateTimeFormat('en-US', { timeZone, weekday: 'long' }).format(at)
  const time = new Intl.DateTimeFormat('sv-SE', { timeZone, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }).format(at)
  const offset = new Intl.DateTimeFormat('en-US', { timeZone, timeZoneName: 'longOffset' }).formatToParts(at).find(p => p.type === 'timeZoneName')?.value ?? ''
  return `Note from Xerxes, not from a person: it is now ${day} ${time} (${timeZone}, ${offset}). Times people mention are in this zone unless they say otherwise. New schedules use this zone unless you pass another.`
}

function toChat(m: ThreadMessage): ChatMessage {
  if (m.role === 'xerxes') return { role: 'assistant', content: m.origin === 'wake' ? fenceUntrusted('earlier_wake_reply', m.text) : m.text }
  // Notices saved by earlier versions can still hold a key from a command.
  if (m.role === 'system') return { role: 'user', content: fenceUntrusted('thread_notice', redactCredentials(m.text)) }
  return { role: 'user', content: `${m.authorName ?? 'Someone'}${m.source === 'voice' ? ' (spoken)' : ''}: ${m.text}` }
}

export interface SupervisorVoiceTurn {
  readonly work: boolean
  readonly onQueued: () => void
  readonly onAction: (summary: string) => void
  readonly onNotice?: (text: string) => void
  readonly isOwner: () => boolean
  readonly onText: (delta: string, toolFree?: boolean) => void
  readonly onBoundary: (text: string, final: boolean, confirming?: boolean) => void
  readonly onEnd: (stop: SupervisorStop) => void
}

interface TurnInput {
  /** Prepared by the local owner before enqueue. Never deserialized from a Hub request. */
  readonly media?: MediaTurn
  readonly threadId: string; readonly requester: UserPrincipal; readonly trigger?: SupervisorTurnTrigger
  /** Original submission key, not the possibly remapped transcript ID. */
  readonly clientMessageId?: string
  readonly causalMessageId?: string; readonly systemAddendum?: string; readonly voiceText?: string
  /** Set in process by the local daemon for one host-captured screenshot. Never read from a Hub request. */
  readonly screenVoice?: true
}

export class SupervisorRunner {
  readonly quotas: SupervisorQuotas
  private readonly clock: () => number
  private readonly tails = new Map<string, Promise<unknown>>()
  private readonly active = new Map<string, AbortController>()
  private readonly pending = new Map<AbortController, TurnInput>()
  private readonly questions = new Map<string, Promise<unknown>>()
  private usage = { windowStart: 0, tokens: 0, costUsd: 0, calls: 0 }
  private closed = false

  constructor(private readonly options: SupervisorRunnerOptions) {
    this.clock = options.clock ?? Date.now
    this.quotas = { ...DEFAULT_SUPERVISOR_QUOTAS, ...options.quotas, turnIdleMs: normalizeIdleMs(options.quotas?.turnIdleMs) }
    const names = options.registry.definitions().map(d => d.function.name)
    assertSupervisorToolCeiling(names)
    const includesAbilities = ABILITY_SPECS.some(s => names.includes(s.providerName))
    if (names.length !== (includesAbilities ? SUPERVISOR_TOOLS.size : SUPERVISOR_TOOLS.size - ABILITY_SPECS.length)) {
      throw new Error('the supervisor registry must hold exactly its configured supervisor tools')
    }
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
  busy(threadId: string): boolean { return this.tails.has(threadId) }
  shutdown(): void { this.closed = true; for (const c of [...this.pending.keys()]) c.abort(new Error('cancelled')) }
  /** Existing Hub v1 permission: stop the current writer, not other users' queued messages. */
  cancelActive(threadId: string): boolean {
    const writer = this.active.get(threadId)
    if (!writer || writer.signal.aborted) return false
    writer.abort(new Error('cancelled'))
    return true
  }
  cancel(threadId: string, clientMessageId?: string): boolean {
    let cancelled = false
    for (const [controller, input] of [...this.pending]) {
      if (controller.signal.aborted || input.threadId !== threadId || (clientMessageId !== undefined && input.clientMessageId !== clientMessageId)) continue
      cancelled = true
      controller.abort(new Error('cancelled'))
    }
    return cancelled
  }

  enqueue(input: TurnInput): Promise<SupervisorTurnResult> {
    // Only questions use the snapshot lane. Explicit requests join the
    // existing writer FIFO and retain their original causal message.
    const voice = input.voiceText && input.causalMessageId ? this.options.localVoice?.(input.causalMessageId, input.requester, input.voiceText) : undefined
    const busy = this.busy(input.threadId)
    const question = !!voice && !voice.work && (busy || this.questions.has(input.threadId))
    const queue = question ? this.questions : this.tails
    const prev = queue.get(input.threadId) ?? Promise.resolve()
    // Register before the first microtask. A cancelled slot settles immediately
    // but remains a FIFO barrier until its predecessor has actually exited.
    const controller = new AbortController(), result = Promise.withResolvers<SupervisorTurnResult>()
    this.pending.set(controller, input)
    let started = false
    const revoke = () => {
      this.pending.delete(controller)
      input.media?.close()
      if (!started) result.resolve({ stop: 'cancelled', toolCalls: 0, modelCalls: 0 })
    }
    controller.signal.addEventListener('abort', revoke, { once: true })
    const start = async () => {
      if (controller.signal.aborted) return
      started = true
      try { result.resolve(await this.run(input, controller, question, voice)) }
      catch (error) { result.reject(error) }
      finally {
        controller.signal.removeEventListener('abort', revoke)
        if (this.pending.delete(controller)) input.media?.close()
      }
    }
    const tail = prev.then(start, start)
    queue.set(input.threadId, tail)
    void tail.then(() => { if (queue.get(input.threadId) === tail) queue.delete(input.threadId) })
    if (this.closed) controller.abort(new Error('cancelled'))
    else if (busy && voice?.work && voice.isOwner()) voice.onQueued()
    const next = result.promise
    return voice ? next.then(result => { voice.onEnd(result.stop); return result }, error => {
      voice.onEnd('model_error'); throw error
    }) : next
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

  private finishWith(threadId: string, requester: UserPrincipal, stop: SupervisorStop, counts: { toolCalls: number; modelCalls: number }, detail?: string, causal?: string): SupervisorTurnResult {
    if (stop !== 'completed' && stop !== 'cancelled' && stop !== 'gone' && detail !== undefined) {
      const { message } = this.options.threads.append({ threadId, role: 'system', text: `Xerxes stopped: ${detail}`, ...(causal === undefined ? {} : { causalMessageId: causal }) })
      this.options.threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
      try { this.options.onStopped?.({ threadId, requester: requester.id, stop, detail }) } catch (error) { this.options.onError?.(error, 'supervisor stop notice') }
    }
    return { stop, ...counts, ...(detail === undefined ? {} : { detail }) }
  }

  private async run(input: TurnInput, controller: AbortController, question: boolean, voice?: SupervisorVoiceTurn): Promise<SupervisorTurnResult> {
    const { threads, registry, model } = this.options, { threadId, requester } = input, counts = { toolCalls: 0, modelCalls: 0 }
    let causal = input.causalMessageId
    const finish = (stop: SupervisorStop, detail?: string) => this.finishWith(threadId, requester, stop, counts, detail, causal)
    // A schedule can meet a used-up limit at every run. Say so once a day, not each time.
    const limited = (error: DailyLimitError): SupervisorTurnResult => {
      const today = new Date(this.clock()).toISOString().slice(0, 10), text = `Xerxes stopped: ${error.message}`
      const said = input.trigger !== undefined && threads.messagesFor(threadId, requester.id, CONTEXT_MESSAGES).some(m => m.role === 'system' && m.text === text && m.at.startsWith(today))
      return said ? { stop: 'quota', ...counts, detail: error.message } : finish('quota', error.message)
    }
    const thread = threads.get(threadId)
    if (!thread) return finish('gone')
    const planReview = input.trigger?.planReview, review = planReview ?? input.trigger?.questionReview
    const planTarget = input.trigger?.target?.planRequestId ? input.trigger.target : undefined
    const answerTool = planReview ? 'answer_plan' : 'answer_question'
    const reviewed = (): SupervisorTurnResult => ({ stop: 'completed', silentNoop: true, ...counts })
    if (review && !review.isCurrent()) return reviewed()
    const aborted = () => controller.signal.reason instanceof IdleTimeoutError
      ? finish('timeout', `${controller.signal.reason.message}; the turn was idle, not just long`) : finish('cancelled')
    const expire = () => controller.abort()
    review?.signal.addEventListener('abort', expire, { once: true })
    const watchdog = startIdleWatchdog(controller, this.quotas.turnIdleMs)
    if (!question) { this.active.set(threadId, controller); threads.setWorking(threadId, true) }
    let captureSink: CaptureTurnSink | undefined
    let media = input.media
    const captureRoute = model.captures
    try {
      try { await this.options.beforeTurn?.(input) } catch (error) {
        return this.closed || controller.signal.aborted
          ? aborted()
          : error instanceof DailyLimitError ? limited(error) : finish('quota', 'superagent admission is paused, killed or over its daily budget')
      }
      if (this.closed || controller.signal.aborted) return aborted()
      const stored = threads.messagesFor(threadId, requester.id, CONTEXT_MESSAGES)
      // A queued request can predate the entire window. Restore it before
      // authorization and ordering so later voice turns stay excluded.
      if (input.trigger === undefined && causal !== undefined && !stored.some(m => m.id === causal)) {
        const request = threads.requestById(threadId, requester.id, causal)
        if (request) stored.unshift(request)
      }
      // Desktop live voice is owner-only. Hub voice messages have no local speaker
      // and keep the normal thread rules; their actions still need Auto.
      if (this.options.localVoice && input.voiceText !== undefined && (!voice || !requester.hubOwner || thread.kind !== 'private' || thread.ownerId !== requester.id ||
          !stored.some(m => m.id === causal && m.role === 'user' && m.source === 'voice' && m.authorId === requester.id))) {
        return finish('denied', 'voice requires a private message from the owner')
      }
      const ownerMessage = input.trigger === undefined && thread.kind === 'private' && thread.ownerId === requester.id
        && !threadId.startsWith(AUTOPILOT_THREAD_PREFIX) && !threadId.startsWith('dot:') && !stored.some(m => m.role === 'user' && m.authorId !== requester.id)
        ? stored.find(m => m.id === input.causalMessageId && m.role === 'user' && m.authorId === requester.id) : undefined
      const screenTurn = input.screenVoice === true && !!voice && ownerMessage?.source === 'voice'
      if (media && (!ownerMessage || !requester.hubOwner || review || (!screenTurn && (voice || ownerMessage.source !== 'text')))) {
        return finish('denied', 'Attachments require a private message from the owner.')
      }
      // Keep idle voice turns in the normal cancellable writer FIFO. Only
      // explicitly conversational messages can stream without a tool boundary.
      const answerOnly = question || (!!voice && !voice.work && !!ownerMessage && conversationalOnly(ownerMessage.text))
      if (requester.hubOwner && !review && !answerOnly) media ??= model.createMediaTurn?.({ threadId, owner: requester.id, ...(ownerMessage ? { ownerText: ownerMessage.text } : {}) })
      captureSink = answerOnly ? undefined : captureRoute?.createSink({ threadId, requester })
      const current = input.trigger === undefined ? stored.find(m => m.id === input.causalMessageId && m.role === 'user') : undefined
      const recall = await this.options.recall?.prepare(thread, requester, stored, current)
      if (controller.signal.aborted) return aborted()
      const state: SupervisorTurnState = {
        ...(recall?.readNotes ? { readNotes: true } : {}),
        ...(recall?.turn ? { memoryTurn: recall.turn } : {}),
        ...(media ? { media } : {}),
        ...(captureSink === undefined || captureRoute === undefined ? {} : { captures: { sink: captureSink, source: captureRoute.source } }),
        ...(ownerMessage ? { privateOwnerMessage: true } : {}),
        ...(input.trigger?.wake ? { wake: input.trigger.wake } : {}),
        ...(voice || input.voiceText !== undefined ? { voice: {
          signal: controller.signal, ...(voice ? { onAction: voice.onAction } : {}), ...(voice?.onNotice ? { onNotice: voice.onNotice } : {}),
        } } : {}),
        threadId, requester, reader: this.options.scopeReader(threadId, requester), denial: undefined,
        ...(planReview ? { planReview } : review ? { questionReview: review } : {}),
        plansRead: new Map(),
        planOwnerText: requester.hubOwner && ownerMessage?.source === 'text' && !voice && input.voiceText === undefined && !this.options.slack?.isOwner(requester.id),
        ...(input.trigger === undefined ? {} : { trigger: input.trigger.kind }),
        ...(input.trigger?.target === undefined ? {} : { target: input.trigger.target }),
        othersInContext: stored.some(m => m.role === 'user' && m.authorId !== requester.id),
        ...(input.trigger === undefined && input.causalMessageId !== undefined ? { causalMessageId: input.causalMessageId } : {}),
      }
      const causalIdx = input.trigger === undefined && input.causalMessageId !== undefined ? stored.findIndex(m => m.id === input.causalMessageId && m.role === 'user') : -1
      // Neither a newer spoken question nor a later prompt for different pixels
      // belongs to this queued writer's instructions.
      let ordered = stored
      if (causalIdx >= 0 && causalIdx < stored.length - 1) {
        const later = stored.slice(causalIdx + 1)
        const skip = new Set(later.filter(m => (this.options.localVoice && m.source === 'voice') || (input.media && m.role === 'user')).map(m => m.id))
        const context = later.filter(m => !skip.has(m.id) && !(m.causalMessageId && skip.has(m.causalMessageId)))
        ordered = [...stored.slice(0, causalIdx), ...context, stored[causalIdx]!].slice(-CONTEXT_MESSAGES)
      }
      if (recall) ordered = ordered.flatMap(recall.recent)
      const messages: ChatMessage[] = ordered.map(toChat)
      const timeNote: ChatMessage | undefined = this.options.timeZone && { role: 'user', content: turnTimeNote(this.clock(), this.options.timeZone()) }
      // Right before what this turn answers, so the earlier conversation stays the same and cacheable.
      if (timeNote && input.trigger === undefined) messages.splice(Math.max(0, messages.length - 1), 0, timeNote)
      if (recall?.context) messages.push({ role: 'user', content: recall.context })
      try {
        const notebook = this.options.notebookContext?.(threadId, requester)
        if (notebook) messages.push({ role: 'user', content: notebook })
      } catch (error) { this.options.onError?.(error, 'supervisor notebook') }
      if (input.trigger !== undefined) {
        let text: string
        try { text = typeof input.trigger.text === 'function' ? input.trigger.text() : input.trigger.text } catch (error) {
          this.options.onError?.(error, 'supervisor wake text')
          return finish('model_error', 'the Hub could not build the wake-up message')
        }
        if (timeNote) messages.push(timeNote)
        messages.push({ role: 'user', content: text })
      }
      const inReplyTo = input.trigger === undefined ? input.causalMessageId ?? stored.filter(m => m.role === 'user').at(-1)?.id : undefined
      causal = inReplyTo
      if (question) {
        const steps = threads.stepsFor(threadId, requester.id, 5).map(s => ({ text: s.text, state: s.state }))
        messages.push({ role: 'user', content: fenceUntrusted('current_activity', JSON.stringify({
          working: this.busy(threadId), steps, status: this.statusDigest(threadId, requester, undefined)?.slice(0, 3000),
        })) })
      }
      const slack = this.options.slack
      const isPrivateSlackTurn = (): boolean => slack !== undefined && input.trigger === undefined && requester.hubOwner
        && state.othersInContext === false && !threadId.startsWith(AUTOPILOT_THREAD_PREFIX) && input.causalMessageId !== undefined
        && stored.some(m => m.id === input.causalMessageId && m.role === 'user' && m.authorId === requester.id)
        && threads.get(threadId)?.kind === 'private' && thread.ownerId === requester.id && slack.isOwner(requester.id)
      const slackTools = slack !== undefined && isPrivateSlackTurn() ? createPrivateSlackTools(slack) : undefined
      const available = registry.definitions().filter(d =>
        !PRIVATE_MEMORY_TOOLS.has(d.function.name) || (d.function.name === 'memory_search' ? recall?.readNotes : recall?.turn))
      const tools = answerOnly ? [] : state.voice ? available.filter(d => {
        const gate = supervisorToolByProviderName(d.function.name)?.gate
        return (gate === 'read' || gate === 'confirm' || d.function.name === 'memory_put') && (media !== undefined || !['view_image', 'view_video'].includes(d.function.name))
      }) : review
        ? registry.definitions().filter(d => d.function.name === 'pending_interactions' || d.function.name === answerTool)
        : planTarget ? registry.definitions().filter(d => ['pending_interactions', 'answer_plan', 'task_digest', 'task_tail', 'task_records'].includes(d.function.name))
        : [...available.filter(d => d.function.name === 'answer_plan' ? state.planOwnerText : media || !['view_image', 'view_video'].includes(d.function.name)), ...(slackTools?.definitions() ?? [])]
      const turnId = `turn-${this.clock().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
      let memoryReply = ''
      let retriedReply = false, partialReply = ''
      let turnTokens = 0, stepSeq = 0, waitingNoticed = false
      // A wake whose every targeted read failed checked nothing, whatever the model says about it.
      let failedRead: TurnFault | undefined, checked = false
      const fault = (): { fault?: TurnFault } => input.trigger === undefined || checked || failedRead === undefined ? {} : { fault: failedRead }
      // Model-free, per-turn feedback on hands-on work; it never blocks or caps a call.
      const delegation = createDelegationTracker()
      const step = (payload: SupervisorStepDraft, at = new Date(this.clock()).toISOString()): void => {
        const record = { turnId, at, ...payload }
        threads.recordStep(threadId, record, [requester.id])
        threads.emit(threadId, 'supervisor.thread_event', { step: stepToWire(record) }, [requester.id])
      }
      const systemPrompt = [this.options.persona, input.systemAddendum?.trim(),
        voice && 'This is live spoken English. Give one or two short, natural sentences. No markdown, URLs, code or lists. Briefly mention useful progress and results. Act only on the latest explicit request. A short answer can refer to your last direct question. If the intent is unclear, ask before acting. Autopilot may start an eligible action and will announce it. Otherwise ask the owner to review the card on screen. Speech never confirms a card or grants permission.',
        question && 'Answer the latest spoken question using the activity snapshot. Work continues separately. Answer only. Do not claim to have started or queued work.',
      ].filter(Boolean).join('\n\n')

      for (;;) {
        if (review && (!review.isCurrent() || counts.modelCalls >= 3)) return reviewed()
        if (controller.signal.aborted) return aborted()
        const reason = this.exhausted(turnTokens, counts.modelCalls)
        if (reason !== undefined) return finish('quota', reason)
        let response: SupervisorModelResponse
        counts.modelCalls += 1
        try {
          if (captureSink !== undefined && captureRoute !== undefined) messages.push(...captureSink.drain(captureRoute.destination))
          if (media) messages.push(...media.drain())
          watchdog.touch()
          if (voice && !voice.isOwner()) return finish('denied', 'voice requires the current owner')
          const context = media ? fitMediaMessages(systemPrompt, tools, messages, ordered.length - 1) : messages
          response = await model.complete({
            system: systemPrompt, messages: context, tools, maxTokens: this.quotas.maxOutputTokens, signal: controller.signal,
            ...(media ? { media } : {}),
            ...(voice ? { onText: (text: string) => {
              if (!controller.signal.aborted && voice.isOwner()) { watchdog.touch(); voice.onText(text, tools.length === 0) }
            } } : {}),
          })
          watchdog.touch()
        } catch (error) {
          if (controller.signal.aborted) return aborted()
          if (review) { this.options.onError?.(error, planReview ? 'plan review' : 'question review'); return reviewed() }
          if (error instanceof DailyLimitError) return limited(error)
          if (error instanceof ModelUnavailableError && this.options.availability !== undefined) {
            if (!waitingNoticed) {
              waitingNoticed = true
              const { message } = threads.append({ threadId, role: 'system', text: `Xerxes is waiting for its model: ${clipText(error.message, 200)} Your request is queued and will run when a machine offering the model is back online.` })
              threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
            }
            counts.modelCalls -= 1
            try { await this.options.availability.wait(controller.signal) } catch { return aborted() }
            watchdog.touch(); continue
          }
          this.options.onError?.(error, 'supervisor model')
          return finish('model_error', `it could not reach its model (${clipText(error instanceof Error ? error.message : String(error), 160)})`)
        }
        if (controller.signal.aborted) return aborted()
        this.usage.calls += 1
        if (response.usage !== undefined) {
          const tokens = Math.max(0, response.usage.inputTokens) + Math.max(0, response.usage.outputTokens)
          this.usage.tokens += tokens; turnTokens += tokens
          if (response.usage.costUsd !== undefined) this.usage.costUsd += Math.max(0, response.usage.costUsd)
        }
        if (response.toolCalls.length > 0) partialReply = ''
        const badReply = review || response.toolCalls.length > 0 ? undefined : replyFault(response, input.trigger === undefined && memoryReply === '')
        // Ask once more, unless part of the reply was already spoken aloud. A declined request would only be declined again.
        if (badReply !== undefined && badReply !== 'declined' && !retriedReply && !(voice && response.text.trim() !== '')) {
          retriedReply = true
          partialReply = response.text.trim()
          continue
        }
        if (state.voice) {
          if ((voice && !voice.isOwner()) || response.toolCalls.some(c => !tools.some(t => t.function.name === c.function.name))) {
            return finish('denied', 'that action is unavailable by voice')
          }
          voice?.onBoundary(response.text, response.toolCalls.length === 0,
            response.toolCalls.some(call => supervisorToolByProviderName(call.function.name)?.gate === 'confirm'))
        }
        if (response.toolCalls.length === 0) {
          // A text reply is an abstention. The daemon escalates the actual question.
          if (review) return reviewed()
          if (badReply === 'declined' && memoryReply === '') {
            const why = response.refusal === undefined ? '' : ` It said: “${clipText(response.refusal.replace(/\s+/g, ' ').trim(), 400)}”`
            if (input.trigger === undefined) return finish('model_error', `the model declined this request, so there is no answer.${why} You can choose another model for Superagent`)
            // A schedule can be declined at every run. Say so once, not each time.
            const text = `The model declined a background check, so it did not run.${why}`
            if (!threads.messagesFor(threadId, requester.id, CONTEXT_MESSAGES).some(m => m.role === 'system' && m.text === text)) {
              const { message } = threads.append({ threadId, role: 'system', text })
              threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
            }
            return { stop: 'completed', silentNoop: true, ...counts, fault: { reason: 'The model declined this check', lasting: true } }
          }
          const answer = response.text.trim(), kept = answer || partialReply, rawTrimmed = kept || memoryReply
          if (input.trigger !== undefined && /^\[SILENT_NOOP\](?:\s|$|:|-)/i.test(rawTrimmed)) return { stop: 'completed', silentNoop: true, ...counts, ...fault() }
          // A person gets an answer or the reason there is none, never a status list posing as one.
          if (rawTrimmed === '' && input.trigger === undefined) {
            return finish('model_error', 'the model sent an empty reply twice, so there is no answer. Send it again or choose another model')
          }
          const note = kept !== '' && (badReply !== undefined || answer === '') ? INCOMPLETE_NOTE
            : answer !== '' && input.trigger === undefined && response.answeredBy !== undefined ? `\n\n_Answered by ${clipText(response.answeredBy, 60)}, because the chosen model declined this request._` : ''
          const said = rawTrimmed === '' ? '' : `${clipText(rawTrimmed, MAX_MESSAGE_CHARS - note.length)}${note}`
          // Only a wake about one task falls back to that task's facts. An owner's schedule with nothing to say stays quiet.
          const facts = input.trigger?.scheduled === true || (said === '' && input.trigger?.target !== undefined) ? this.statusDigest(threadId, requester, input.trigger) : undefined
          const text = said === '' ? facts : facts === undefined ? said : `${said}\n\n${facts}`
          if (text === undefined) return { stop: 'completed', ...(input.trigger !== undefined ? { silentNoop: true } : {}), ...counts, ...fault() }
          const { message } = threads.append({
            threadId, role: 'xerxes', text,
            ...(inReplyTo === undefined ? {} : { causalMessageId: inReplyTo }),
            ...(input.trigger === undefined ? {} : { origin: 'wake' as const }),
          })
          threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
          threads.publishReply(threadId, { id: message.id, text: message.text, ...(inReplyTo === undefined ? {} : { inReplyTo }) })
          return { stop: 'completed', ...counts, ...fault(), reply: message }
        }
        memoryReply = response.toolCalls.every(c => c.function.name === 'memory_put') ? response.text.trim() || memoryReply : ''
        messages.push({ role: 'assistant', content: response.text, tool_calls: response.toolCalls })
        const said = response.text.trim()
        if (said !== '') step({ id: `${turnId}-${(stepSeq += 1)}`, kind: 'say', text: clipText(said, STEP_TEXT_CHARS), state: 'done' })
        // A batched answer cannot have seen a read from the same model response.
        if (response.toolCalls.some(c => c.function.name === 'pending_interactions') && response.toolCalls.some(c => c.function.name === 'answer_plan')) {
          return review || planTarget ? reviewed() : finish('denied', 'Read the waiting plan before deciding it in a separate step.')
        }
        for (const call of response.toolCalls) {
          if (controller.signal.aborted) return aborted()
          if (planTarget && (!tools.some(t => t.function.name === call.function.name) || call.function.arguments.workspace_id !== planTarget.workspaceId ||
              call.function.arguments.task_id !== planTarget.sessionId || (call.function.name === 'answer_plan' && call.function.arguments.request_id !== planTarget.planRequestId))) return reviewed()
          if (review) {
            // Tool definitions are suggestions to the model. Enforce the scope at dispatch too.
            const { name, arguments: args } = call.function
            if (!review.isCurrent() || args.workspace_id !== review.workspaceId || args.task_id !== review.sessionId ||
                !(name === 'pending_interactions' || (name === answerTool && args.request_id === review.requestId))) return reviewed()
          }
          if (counts.toolCalls >= this.quotas.maxToolCallsPerTurn) return finish('tool_cap', `it reached the limit of ${this.quotas.maxToolCallsPerTurn} tool calls in one turn`)
          counts.toolCalls += 1
          const stepId = `${turnId}-${(stepSeq += 1)}`, label = supervisorStepLabel(call.function.name, call.function.arguments)
          // A follow-up may arrive while the tool runs. Updating its state must keep its place.
          const startedAt = new Date(this.clock()).toISOString()
          step({ id: stepId, kind: 'tool', tool: call.function.name, text: label, state: 'running' }, startedAt)
          let content: string, failed = false, missing = false
          watchdog.touch()
          try {
            if (call.function.name === SLACK_LIST_TOOL || call.function.name === SLACK_PREPARE_TOOL) {
              if (slackTools === undefined || !isPrivateSlackTurn()) { state.denial = 'Slack tools require a private turn from the current Hub owner.'; throw new Error(state.denial) }
              content = await slackTools.execute(call, { metadata: { slackOwner: requester.id, slackCausalId: input.causalMessageId } }, controller.signal)
            } else content = await registry.execute(call, { metadata: { [TURN_METADATA_KEY]: state } }, controller.signal)
            watchdog.touch()
          } catch (error) {
            if (controller.signal.aborted) return aborted()
            failed = true; missing = isMissing(error); content = error instanceof Error ? error.message : String(error)
          }
          if (this.closed || controller.signal.aborted) return aborted()
          const gate = supervisorToolByProviderName(call.function.name)?.gate
          if (gate === 'read' && !LISTING_TOOLS.has(call.function.name)) {
            if (!failed) checked = true
            else if (failedRead === undefined || (missing && !failedRead.lasting)) {
              const why = redactString(content).replace(/^Function \w+: /, '').replace(/\s+/g, ' ').trim()
              failedRead = { reason: `${label} failed: ${clipText(why, 200)}`, lasting: missing }
            }
          } else if (gate === 'confirm' && !failed) checked = true
          step({ id: stepId, kind: 'tool', tool: call.function.name, text: label, state: failed ? 'error' : 'done' }, startedAt)
          if (call.function.name === 'pending_interactions' && (failed || content.length > TOOL_RESULT_CHARS)) state.plansRead?.clear()
          messages.push({ role: 'tool', name: call.function.name, tool_call_id: call.id, content: fenceUntrusted(`tool_result.${call.function.name}`, clipText(content, TOOL_RESULT_CHARS)), ...(failed ? { is_error: true } : {}) })
          delegation.observe(call.function.name, call.function.arguments, content, failed)
          if (review && (failed || call.function.name === answerTool)) return reviewed()
          if (state.denial !== undefined) return finish('denied', state.denial)
          if (failed && call.function.name === 'memory_put') memoryReply = [memoryReply, 'I couldn’t save that memory.'].filter(Boolean).join('\n')
        }
        // Added after the whole batch so the provider still sees contiguous tool results.
        const delegationNote = delegation.flush()
        if (delegationNote !== undefined) messages.push({ role: 'user', content: delegationNote })
      }
    } finally {
      review?.signal.removeEventListener('abort', expire)
      // Prepared attachments belong to the queue slot, including pre-start cancellation.
      if (!input.media) media?.close()
      captureSink?.close(); watchdog.stop()
      if (!question) { this.active.delete(threadId); if (!this.closed) threads.setWorking(threadId, false) }
    }
  }

  private statusDigest(threadId: string, requester: UserPrincipal, trigger: SupervisorTurnTrigger | undefined): string | undefined {
    const direct = trigger === undefined, status = this.options.status
    if (status === undefined) return direct ? formatSupervisorStatus({ snapshot: EMPTY_STATUS, now: this.clock(), mode: 'direct', failure: 'this Hub cannot report its live task state' }) : undefined
    let snapshot: StatusSnapshot
    try {
      snapshot = status.read({ threadId, requester, ...(trigger === undefined ? {} : { trigger: trigger.kind }), ...(trigger?.target === undefined ? {} : { target: trigger.target }) })
    } catch (error) {
      this.options.onError?.(error, 'supervisor status')
      return direct ? formatSupervisorStatus({ snapshot: EMPTY_STATUS, now: this.clock(), mode: 'direct', failure: clipText(error instanceof Error ? error.message : String(error), 200) }) : undefined
    }
    return formatSupervisorStatus({ snapshot, now: this.clock(), mode: direct ? 'direct' : 'wake', ...(trigger?.target === undefined ? {} : { focus: trigger.target }) })
  }
}
