// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolRegistry } from '../../executors/toolRegistry.js'
import { completeLlm, type LlmClient } from '../../llms/client.js'
import { redactString } from '../../security/redact.js'
import type { ChatMessage } from '../../types/messages.js'
import type { ToolCall, ToolDefinition } from '../../types/toolCalls.js'
import type { CaptureDestination, CaptureSource, CaptureTurnSink } from './abilities/captureSink.js'
import { ABILITY_SPECS } from './abilities/catalog.js'
import { clipText } from './audit.js'
import { DIGEST_SYSTEM_PROMPT, fenceUntrusted, formatSupervisorStatus, type DigestSummarizer, type DigestSummaryInput, type StatusSnapshot } from './digests.js'
import { DEFAULT_TURN_IDLE_MS, IdleTimeoutError, normalizeIdleMs, startIdleWatchdog } from './idleWatchdog.js'
import { ModelUnavailableError, type ModelAvailability } from './modelAvailability.js'
import { SUPERVISOR_TOOLS, assertSupervisorToolCeiling } from './schemas.js'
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
  readonly system: string; readonly messages: readonly ChatMessage[]; readonly tools: readonly ToolDefinition[]
  readonly maxTokens: number; readonly signal?: AbortSignal
}
export interface SupervisorModelResponse { readonly text: string; readonly toolCalls: readonly ToolCall[]; readonly usage?: SupervisorModelUsage }
export interface SupervisorModelPort {
  readonly id: string; readonly reportsCost: boolean
  readonly captures?: {
    readonly destination: CaptureDestination
    readonly createSink: (input: { readonly threadId: string; readonly requester: UserPrincipal }) => CaptureTurnSink
    readonly source: (workspace: string, viewId: string) => CaptureSource
  } | undefined
  quote?(request: SupervisorModelRequest): { readonly tokens?: number; readonly usd?: number }
  complete(request: SupervisorModelRequest): Promise<SupervisorModelResponse>
}

export function createLlmModelPort(client: LlmClient, model: string, options: { readonly timeoutMs?: number; readonly captures?: SupervisorModelPort['captures'] } = {}): SupervisorModelPort {
  return {
    id: model, reportsCost: false, ...(options.captures === undefined ? {} : { captures: options.captures }),
    async complete(request) {
      const c = await completeLlm(client, {
        model, messages: [{ role: 'system', content: request.system }, ...request.messages], maxTokens: request.maxTokens,
        temperature: 0, querySource: 'classification', ...(request.tools.length === 0 ? {} : { tools: request.tools }),
      }, request.signal, options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs })
      return { text: c.content, toolCalls: c.toolCalls, ...(c.usage === undefined ? {} : { usage: { inputTokens: c.usage.inputTokens, outputTokens: c.usage.outputTokens } }) }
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
  readonly questionReview?: SupervisorTurnState['questionReview']
  readonly kind: 'autopilot' | 'watch'; readonly text: string | (() => string)
  readonly target?: { readonly workspaceId: string; readonly sessionId: string }; readonly scheduled?: boolean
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
}
export interface SupervisorStoppedInfo { readonly threadId: string; readonly requester: string; readonly stop: Exclude<SupervisorStop, 'completed' | 'cancelled' | 'gone'>; readonly detail: string }

export interface SupervisorRunnerOptions {
  readonly threads: SupervisorThreads; readonly registry: ToolRegistry; readonly slack?: SupervisorSlackPort
  readonly model: SupervisorModelPort; readonly persona: string; readonly quotas?: Partial<SupervisorQuotas>
  readonly scopeReader: (threadId: string, requester: UserPrincipal) => SupervisorTurnState['reader']
  readonly notebookContext?: (threadId: string, requester: UserPrincipal) => string
  readonly status?: SupervisorStatusPort
  readonly beforeTurn?: (input: Parameters<SupervisorRunner['enqueue']>[0]) => Promise<void>
  readonly clock?: () => number; readonly onStopped?: (info: SupervisorStoppedInfo) => void
  readonly onError?: (error: unknown, context: string) => void; readonly availability?: ModelAvailability
}

const CONTEXT_MESSAGES = 40, TOOL_RESULT_CHARS = 60_000, STEP_TEXT_CHARS = 400
const EMPTY_STATUS: StatusSnapshot = { tasks: [], attention: [] }

const STEP_LABELS: Readonly<Record<string, string>> = {
  workspace_list: 'Listing workspaces', tasks_list: 'Listing tasks', task_digest: 'Reading a task summary',
  task_tail: 'Reading a task’s latest steps', pending_interactions: 'Checking what tasks are waiting on',
  answer_question: 'Answering a question', answer_permission: 'Refusing a human-only permission request',
  task_start: 'Starting a task', task_steer: 'Steering a task', task_stop: 'Stopping a task',
  agent_message: 'Messaging an agent', goal_set: 'Setting a goal', model_set: 'Changing a task’s model',
  workspace_read: 'Reading a workspace file', workspace_write: 'Writing a workspace file', workspace_edit: 'Editing a workspace file',
  workspace_run: 'Running a workspace command', workspace_glob: 'Finding workspace files', workspace_grep: 'Searching workspace',
  swarm_launch: 'Launching a swarm worker', swarm_post: 'Posting to the swarm board',
  web_search: 'Searching the web', web_fetch: 'Fetching a web page', browser_action: 'Driving the browser', github_read: 'Reading GitHub',
  dot_spawn: 'Spawning a child Dot', dot_list: 'Listing child Dots', dot_control: 'Updating a child Dot',
  dot_memory: 'Updating Dot memory', dot_message: 'Messaging a child Dot',
  watch_create: 'Creating a world watcher', watch_list: 'Listing world watchers', watch_control: 'Updating a world watcher',
  inbox_post: 'Posting to inbox', briefing_generate: 'Composing executive briefing', notify_user: 'Sending a notice',
}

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
    const cmd = rawTrim(a.command), tok = cmd || (rawTrim(a.script).split(/[\s|;&<>]+/)[0] ?? '')
    return tok ? `Running ${clipText(redactString(tok), 36)}` : undefined
  },
  swarm_launch: a => { const w = cleanArg(a.name, 24); return w ? `Launching swarm worker ${w}` : undefined },
  task_start: a => { const rt = rawTrim(a.runtime); return rt && rt !== 'xerxes' ? `Starting ${clipText(rt, 24)} task` : undefined },
  dot_spawn: a => { const n = cleanArg(a.name, 32); return n ? `Spawning Dot ${n}` : undefined },
  dot_control: a => { const act = rawTrim(a.action); return act ? `Dot ${act}` : undefined },
  dot_message: a => { const id = cleanArg(a.dot_id, 32); return id ? `Messaging Dot ${id}` : undefined },
  watch_create: a => { const t = cleanArg(a.target, 40); return t ? `Watching ${t}` : undefined },
}

export function supervisorStepLabel(name: string, args: Readonly<Record<string, unknown>>): string {
  return STEP_FORMATTERS[name]?.(args) ?? STEP_LABELS[name] ?? name.replaceAll('_', ' ')
}

function toChat(m: ThreadMessage): ChatMessage {
  if (m.role === 'xerxes') return { role: 'assistant', content: m.origin === 'wake' ? fenceUntrusted('earlier_wake_reply', m.text) : m.text }
  if (m.role === 'system') return { role: 'user', content: fenceUntrusted('thread_notice', m.text) }
  return { role: 'user', content: `${m.authorName ?? 'Someone'}${m.source === 'voice' ? ' (spoken)' : ''}: ${m.text}` }
}

export class SupervisorRunner {
  readonly quotas: SupervisorQuotas
  private readonly clock: () => number
  private readonly tails = new Map<string, Promise<unknown>>()
  private readonly active = new Map<string, AbortController>()
  private readonly replyTo = new Map<string, string>()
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
  shutdown(): void { this.closed = true; for (const c of this.active.values()) c.abort(new Error('cancelled')) }
  cancel(threadId: string): boolean { const c = this.active.get(threadId); if (!c) return false; c.abort(new Error('cancelled')); return true }

  enqueue(input: {
    readonly threadId: string; readonly requester: UserPrincipal; readonly trigger?: SupervisorTurnTrigger
    readonly causalMessageId?: string; readonly systemAddendum?: string
  }): Promise<SupervisorTurnResult> {
    const prev = this.tails.get(input.threadId) ?? Promise.resolve()
    const start = (): Promise<SupervisorTurnResult> => (this.closed ? Promise.resolve({ stop: 'cancelled', toolCalls: 0, modelCalls: 0 }) : this.run(input))
    const next = prev.then(start, start)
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

  private finishWith(threadId: string, requester: UserPrincipal, stop: SupervisorStop, counts: { toolCalls: number; modelCalls: number }, detail?: string): SupervisorTurnResult {
    if (stop !== 'completed' && stop !== 'cancelled' && stop !== 'gone' && detail !== undefined) {
      const causal = this.replyTo.get(threadId)
      const { message } = this.options.threads.append({ threadId, role: 'system', text: `XERXES stopped: ${detail}`, ...(causal === undefined ? {} : { causalMessageId: causal }) })
      this.options.threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
      try { this.options.onStopped?.({ threadId, requester: requester.id, stop, detail }) } catch (error) { this.options.onError?.(error, 'supervisor stop notice') }
    }
    return { stop, ...counts, ...(detail === undefined ? {} : { detail }) }
  }

  private async run(input: {
    readonly threadId: string; readonly requester: UserPrincipal; readonly trigger?: SupervisorTurnTrigger
    readonly causalMessageId?: string; readonly systemAddendum?: string
  }): Promise<SupervisorTurnResult> {
    const { threads, registry, model } = this.options, { threadId, requester } = input, counts = { toolCalls: 0, modelCalls: 0 }
    const thread = threads.get(threadId)
    if (!thread) return this.finishWith(threadId, requester, 'gone', counts)
    const review = input.trigger?.questionReview
    const reviewed = (): SupervisorTurnResult => ({ stop: 'completed', silentNoop: true, ...counts })
    if (review && !review.isCurrent()) return reviewed()
    const controller = new AbortController()
    const expire = () => controller.abort()
    review?.signal.addEventListener('abort', expire, { once: true })
    this.active.set(threadId, controller)
    const watchdog = startIdleWatchdog(controller, this.quotas.turnIdleMs)
    threads.setWorking(threadId, true)
    let captureSink: CaptureTurnSink | undefined
    const captureRoute = model.captures
    try {
      try { await this.options.beforeTurn?.(input) } catch {
        return this.closed || controller.signal.aborted
          ? this.aborted(controller, threadId, requester, counts)
          : this.finishWith(threadId, requester, 'quota', counts, 'superagent admission is paused, killed or over its daily budget')
      }
      if (this.closed || controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
      const stored = threads.messagesFor(threadId, requester.id, CONTEXT_MESSAGES)
      captureSink = captureRoute?.createSink({ threadId, requester })
      const state: SupervisorTurnState = {
        ...(captureSink === undefined || captureRoute === undefined ? {} : { captures: { sink: captureSink, source: captureRoute.source } }),
        threadId, requester, reader: this.options.scopeReader(threadId, requester), denial: undefined,
        ...(review ? { questionReview: review } : {}),
        ...(input.trigger === undefined ? {} : { trigger: input.trigger.kind }),
        ...(input.trigger?.target === undefined ? {} : { target: input.trigger.target }),
        othersInContext: stored.some(m => m.role === 'user' && m.authorId !== requester.id),
        ...(input.trigger === undefined && input.causalMessageId !== undefined ? { causalMessageId: input.causalMessageId } : {}),
      }
      const causalIdx = input.trigger === undefined && input.causalMessageId !== undefined ? stored.findIndex(m => m.id === input.causalMessageId && m.role === 'user') : -1
      const ordered = causalIdx >= 0 && causalIdx < stored.length - 1 ? [...stored.slice(0, causalIdx), ...stored.slice(causalIdx + 1), stored[causalIdx]!] : stored
      const messages: ChatMessage[] = ordered.map(toChat)
      const notebook = this.options.notebookContext?.(threadId, requester)
      if (notebook) messages.push({ role: 'user', content: notebook })
      if (input.trigger !== undefined) {
        let text: string
        try { text = typeof input.trigger.text === 'function' ? input.trigger.text() : input.trigger.text } catch (error) {
          this.options.onError?.(error, 'supervisor wake text')
          return this.finishWith(threadId, requester, 'model_error', counts, 'the Hub could not build the wake-up message')
        }
        messages.push({ role: 'user', content: text })
      }
      const inReplyTo = input.trigger === undefined ? input.causalMessageId ?? stored.filter(m => m.role === 'user').at(-1)?.id : undefined
      if (inReplyTo === undefined) this.replyTo.delete(threadId); else this.replyTo.set(threadId, inReplyTo)
      const slack = this.options.slack
      const isPrivateSlackTurn = (): boolean => slack !== undefined && input.trigger === undefined && requester.hubOwner
        && state.othersInContext === false && !threadId.startsWith(AUTOPILOT_THREAD_PREFIX) && input.causalMessageId !== undefined
        && stored.some(m => m.id === input.causalMessageId && m.role === 'user' && m.authorId === requester.id)
        && threads.get(threadId)?.kind === 'private' && thread.ownerId === requester.id && slack.isOwner(requester.id)
      const slackTools = slack !== undefined && isPrivateSlackTurn() ? createPrivateSlackTools(slack) : undefined
      const tools = review
        ? registry.definitions().filter(d => d.function.name === 'pending_interactions' || d.function.name === 'answer_question')
        : [...registry.definitions(), ...(slackTools?.definitions() ?? [])]
      const turnId = `turn-${this.clock().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
      let turnTokens = 0, stepSeq = 0, waitingNoticed = false
      const step = (payload: SupervisorStepDraft): void => {
        const record = { turnId, at: new Date(this.clock()).toISOString(), ...payload }
        threads.recordStep(threadId, record, [requester.id])
        threads.emit(threadId, 'supervisor.thread_event', { step: stepToWire(record) }, [requester.id])
      }
      const systemPrompt = input.systemAddendum?.trim() ? `${this.options.persona}\n\n${input.systemAddendum.trim()}` : this.options.persona

      for (;;) {
        if (review && (!review.isCurrent() || counts.modelCalls >= 3)) return reviewed()
        if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
        const reason = this.exhausted(turnTokens, counts.modelCalls)
        if (reason !== undefined) return this.finishWith(threadId, requester, 'quota', counts, reason)
        let response: SupervisorModelResponse
        counts.modelCalls += 1
        try {
          if (captureSink !== undefined && captureRoute !== undefined) messages.push(...captureSink.drain(captureRoute.destination))
          watchdog.touch()
          response = await model.complete({ system: systemPrompt, messages, tools, maxTokens: this.quotas.maxOutputTokens, signal: controller.signal })
          watchdog.touch()
        } catch (error) {
          if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
          if (review) { this.options.onError?.(error, 'question review'); return reviewed() }
          if (error instanceof ModelUnavailableError && this.options.availability !== undefined) {
            if (!waitingNoticed) {
              waitingNoticed = true
              const { message } = threads.append({ threadId, role: 'system', text: `XERXES is waiting for its model: ${clipText(error.message, 200)} Your request is queued and will run when a machine offering the model is back online.` })
              threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
            }
            counts.modelCalls -= 1
            try { await this.options.availability.wait(controller.signal) } catch { return this.aborted(controller, threadId, requester, counts) }
            watchdog.touch(); continue
          }
          this.options.onError?.(error, 'supervisor model')
          return this.finishWith(threadId, requester, 'model_error', counts, `it could not reach its model (${clipText(error instanceof Error ? error.message : String(error), 160)})`)
        }
        if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
        this.usage.calls += 1
        if (response.usage !== undefined) {
          const tokens = Math.max(0, response.usage.inputTokens) + Math.max(0, response.usage.outputTokens)
          this.usage.tokens += tokens; turnTokens += tokens
          if (response.usage.costUsd !== undefined) this.usage.costUsd += Math.max(0, response.usage.costUsd)
        }
        if (response.toolCalls.length === 0) {
          // A text reply is an abstention. The daemon escalates the actual question.
          if (review) return reviewed()
          const rawTrimmed = response.text.trim()
          if (input.trigger !== undefined && /^\[SILENT_NOOP\](?:\s|$|:|-)/i.test(rawTrimmed)) return { stop: 'completed', silentNoop: true, ...counts }
          const said = clipText(rawTrimmed, MAX_MESSAGE_CHARS)
          const facts = said === '' || input.trigger?.scheduled === true ? this.statusDigest(threadId, requester, input.trigger) : undefined
          const text = said === '' ? facts : facts === undefined ? said : `${said}\n\n${facts}`
          if (text === undefined) return { stop: 'completed', ...(input.trigger !== undefined ? { silentNoop: true } : {}), ...counts }
          const { message } = threads.append({
            threadId, role: 'xerxes', text,
            ...(inReplyTo === undefined ? {} : { causalMessageId: inReplyTo }),
            ...(input.trigger === undefined && said !== '' ? {} : { origin: 'wake' as const }),
          })
          threads.emit(threadId, 'supervisor.thread_event', { message: messageToWire(message) })
          threads.publishReply(threadId, { id: message.id, text: message.text, ...(inReplyTo === undefined ? {} : { inReplyTo }) })
          return { stop: 'completed', ...counts, reply: message }
        }
        messages.push({ role: 'assistant', content: response.text, tool_calls: response.toolCalls })
        const said = response.text.trim()
        if (said !== '') step({ id: `${turnId}-${(stepSeq += 1)}`, kind: 'say', text: clipText(said, STEP_TEXT_CHARS), state: 'done' })
        for (const call of response.toolCalls) {
          if (review) {
            // Tool definitions are suggestions to the model. Enforce the scope at dispatch too.
            const { name, arguments: args } = call.function
            if (!review.isCurrent() || args.workspace_id !== review.workspaceId || args.task_id !== review.sessionId ||
                !(name === 'pending_interactions' || (name === 'answer_question' && args.request_id === review.requestId))) return reviewed()
          }
          if (counts.toolCalls >= this.quotas.maxToolCallsPerTurn) return this.finishWith(threadId, requester, 'tool_cap', counts, `it reached the limit of ${this.quotas.maxToolCallsPerTurn} tool calls in one turn`)
          counts.toolCalls += 1
          const stepId = `${turnId}-${(stepSeq += 1)}`, label = supervisorStepLabel(call.function.name, call.function.arguments)
          step({ id: stepId, kind: 'tool', tool: call.function.name, text: label, state: 'running' })
          let content: string, failed = false
          watchdog.touch()
          try {
            if (call.function.name === SLACK_LIST_TOOL || call.function.name === SLACK_PREPARE_TOOL) {
              if (slackTools === undefined || !isPrivateSlackTurn()) { state.denial = 'Slack tools require a private turn from the current Hub owner.'; throw new Error(state.denial) }
              content = await slackTools.execute(call, { metadata: { slackOwner: requester.id, slackCausalId: input.causalMessageId } }, controller.signal)
            } else content = await registry.execute(call, { metadata: { [TURN_METADATA_KEY]: state } }, controller.signal)
            watchdog.touch()
          } catch (error) {
            if (controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
            failed = true; content = error instanceof Error ? error.message : String(error)
          }
          if (this.closed || controller.signal.aborted) return this.aborted(controller, threadId, requester, counts)
          step({ id: stepId, kind: 'tool', tool: call.function.name, text: label, state: failed ? 'error' : 'done' })
          messages.push({ role: 'tool', name: call.function.name, tool_call_id: call.id, content: fenceUntrusted(`tool_result.${call.function.name}`, clipText(content, TOOL_RESULT_CHARS)), ...(failed ? { is_error: true } : {}) })
          if (review && (failed || call.function.name === 'answer_question')) return reviewed()
          if (state.denial !== undefined) return this.finishWith(threadId, requester, 'denied', counts, state.denial)
        }
      }
    } finally {
      review?.signal.removeEventListener('abort', expire)
      captureSink?.close(); watchdog.stop(); this.active.delete(threadId); this.replyTo.delete(threadId)
      if (!this.closed) threads.setWorking(threadId, false)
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

  private aborted(controller: AbortController, threadId: string, requester: UserPrincipal, counts: { toolCalls: number; modelCalls: number }): SupervisorTurnResult {
    const reason = controller.signal.reason
    return reason instanceof IdleTimeoutError
      ? this.finishWith(threadId, requester, 'timeout', counts, `${reason.message}; the turn was idle, not just long`)
      : this.finishWith(threadId, requester, 'cancelled', counts)
  }
}
