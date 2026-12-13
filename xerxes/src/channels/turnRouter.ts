// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { DaemonEvent, DaemonRuntime, DaemonSession, OpenSessionOptions } from '../daemon/runtime.js'
import { scanContextContent } from '../security/promptScanner.js'
import { ChannelManager } from './manager.js'
import { recordValue } from './relay.js'
import type { ChannelSessionIndex } from './sessionIndex.js'
import { createSessionResetPolicy, shouldReset, type SessionResetPolicy, type SessionResetPolicyInput } from './sessionReset.js'
import { chunkText, sliceWithoutLoneSurrogate } from './textChunking.js'
import { createChannelMessage, MessageDirection, type ChannelMessage } from './types.js'
import { isRecord, nonBlank, positiveInteger, redactOutboundText, sleepUntilAbort, stringOrEmpty } from './webhookRelay.js'

const JOURNAL_MAX = 500
const MAX_PREVIEW_CHARS = 4_096
const TRUNC_MARKER = '…[truncated]'
const IMMEDIATE_CMDS = new Set(['stop', 'cancel', 'help', 'commands', 'status', 'context', 'usage', 'history'])
const GROUP_TYPES = new Set(['group', 'supergroup', 'channel'])
const HELP_TEXT = [
  'Channel commands:',
  '/ask <prompt> — run an agent turn',
  '/status — show channel session status',
  '/context — show channel session token usage',
  '/new — start a fresh channel session',
  '/stop — cancel the active channel turn',
  '/approve, /deny — answer a pending tool approval',
  '/answer <text> — answer a pending question',
].join('\n')

export interface ChannelWorkspace {
  appendDailyNote(text: string): Promise<string>
  loadContext(): Promise<Readonly<{ readonly prompt: string }>>
}
export type ChannelPreviewPolicy = boolean | ((message: ChannelMessage) => boolean)
export type ChannelPreviewInterval = number | ((message: ChannelMessage) => number)
export interface ChannelInteractionPort {
  respondPermission(requestId: string, response: string): boolean
  respondQuestion(requestId: string, answers: Readonly<Record<string, string>>): boolean
}

type ChannelWait =
  | { readonly kind: 'approval'; readonly requestId: string; readonly requester: string | undefined }
  | { readonly kind: 'question'; readonly requestId: string; readonly questionId: string; readonly options: readonly string[]; readonly requester: string | undefined }

export interface ChannelTurnRouterOptions {
  readonly agentId?: string; readonly channels: ChannelManager; readonly clock?: () => Date; readonly cwd?: string
  readonly idleSessionTtlMs?: number; readonly interactions?: ChannelInteractionPort; readonly maxPendingPerSession?: number
  readonly onError?: (error: unknown, message: ChannelMessage) => void; readonly previewInterval?: ChannelPreviewInterval
  readonly runtime: DaemonRuntime; readonly sessionIndex?: ChannelSessionIndex
  readonly sessionResetPolicy?: SessionResetPolicy | SessionResetPolicyInput
  readonly streamPreviews?: ChannelPreviewPolicy; readonly typingInterval?: number; readonly workspace?: ChannelWorkspace
}

/** Routes normalized platform messages into serialized native agent turns with preview & interaction support. */
export class ChannelTurnRouter {
  private readonly agentId: string
  private readonly channels: ChannelManager
  private readonly clock: () => Date
  private readonly cwd: string | undefined
  private readonly idleSessionTtlMs: number
  private readonly interactions: ChannelInteractionPort | undefined
  private readonly maxPendingPerSession: number
  private readonly onError: ((error: unknown, message: ChannelMessage) => void) | undefined
  private readonly pendingBySession = new Map<string, Promise<void>>()
  private readonly pendingCounts = new Map<string, number>()
  private readonly previewInterval: ChannelPreviewInterval
  private readonly resetPolicy: SessionResetPolicy
  private readonly resetState = new Map<string, { readonly lastMessageAt: Date; readonly messageCount: number }>()
  private readonly runtime: DaemonRuntime
  private readonly sessionIndex: ChannelSessionIndex | undefined
  private readonly streamPreviews: ChannelPreviewPolicy
  private readonly typingInterval: number
  private readonly waits = new Map<string, ChannelWait>()
  private readonly workspace: ChannelWorkspace | undefined

  constructor(options: ChannelTurnRouterOptions) {
    this.agentId = nonBlank(options.agentId) ?? 'default'
    this.channels = options.channels
    this.clock = options.clock ?? (() => new Date())
    this.cwd = nonBlank(options.cwd)
    const ttl = options.idleSessionTtlMs ?? 24 * 60 * 60 * 1_000
    if (!Number.isFinite(ttl) || ttl < 0) throw new RangeError('idleSessionTtlMs must be a non-negative finite number')
    this.idleSessionTtlMs = ttl
    this.interactions = options.interactions
    this.maxPendingPerSession = positiveInteger(options.maxPendingPerSession ?? 32, 'maxPendingPerSession')
    this.onError = options.onError
    this.previewInterval = options.previewInterval ?? 1_000
    if (typeof this.previewInterval === 'number') positiveInteger(this.previewInterval, 'previewInterval')
    this.resetPolicy = createSessionResetPolicy(options.sessionResetPolicy)
    this.runtime = options.runtime
    this.sessionIndex = options.sessionIndex
    this.streamPreviews = options.streamPreviews ?? true
    this.typingInterval = positiveInteger(options.typingInterval ?? 8_000, 'typingInterval')
    this.workspace = options.workspace
  }

  async handle(message: ChannelMessage): Promise<void> {
    if (!message.text.trim()) return
    const userId = nonBlank(message.channelUserId), roomId = nonBlank(message.roomId)
    const chatType = strMeta(message, 'chat_type').toLowerCase()
    if ((userId === undefined && roomId === undefined) || (GROUP_TYPES.has(chatType) && roomId === undefined)) {
      this.report(new ChannelRoutingError(message.channel), message); return
    }
    const key = channelSessionKey(message), slash = parseCmd(message.text)
    if (slash && IMMEDIATE_CMDS.has(slash.name)) {
      await this.journalInbound(message); await this.handleCommand(message, key, slash); return
    }
    const wait = this.waits.get(key)
    if (wait) { await this.journalInbound(message); await this.answerWait(message, key, wait, slash); return }
    const cutoff = validDate(this.clock()).getTime() - this.idleSessionTtlMs
    for (const [k, a] of this.resetState) {
      if (a.lastMessageAt.getTime() < cutoff && !this.pendingCounts.has(k)) { this.resetState.delete(k); this.runtime.evictSession(k) }
    }
    const pendingCount = this.pendingCounts.get(key) ?? 0
    if (pendingCount >= this.maxPendingPerSession) {
      const err = new ChannelQueueFullError(message.channel, key, this.maxPendingPerSession)
      this.report(err, message); throw err
    }
    this.pendingCounts.set(key, pendingCount + 1)
    const previous = this.pendingBySession.get(key) ?? Promise.resolve()
    const current = previous.catch(() => undefined).then(async () => {
      await this.journalInbound(message)
      const cmd = parseCmd(message.text)
      if (cmd) await this.handleCommand(message, key, cmd)
      else await this.runTurn(message, key, formatChannelPrompt(message, message.text))
    })
    this.pendingBySession.set(key, current)
    try { await current } catch (error) { this.report(error, message); throw error } finally {
      const rem = (this.pendingCounts.get(key) ?? 1) - 1
      if (rem > 0) this.pendingCounts.set(key, rem); else this.pendingCounts.delete(key)
      if (this.pendingBySession.get(key) === current) this.pendingBySession.delete(key)
    }
  }

  private async handleCommand(message: ChannelMessage, key: string, cmd: ChannelCommand): Promise<void> {
    if (cmd.name === 'ask') {
      if (!cmd.arguments) { await this.reply(message, 'Usage: /ask <prompt>'); return }
      await this.runTurn(message, key, formatChannelPrompt(message, cmd.arguments)); return
    }
    if (cmd.name === 'help' || cmd.name === 'commands') { await this.reply(message, HELP_TEXT); return }
    if (cmd.name === 'approve' || cmd.name === 'deny' || cmd.name === 'answer') { await this.reply(message, 'Nothing is waiting for an answer.'); return }
    if (cmd.name === 'new' || cmd.name === 'reset') {
      this.runtime.evictSession(key); this.resetState.delete(key)
      await this.sessionIndex?.set(key, (await this.runtime.openSession(key, this.agentId, this.cwdOpt())).id)
      await this.reply(message, 'Started a new channel session.'); return
    }
    if (cmd.name === 'stop' || cmd.name === 'cancel') {
      this.waits.delete(key)
      await this.reply(message, this.runtime.cancelTurn(key) ? 'Cancellation requested.' : 'No active channel turn to cancel.'); return
    }
    if (cmd.name === 'status') {
      const s = this.runtime.status()
      await this.reply(message, `Xerxes status: runtime=${strTrim(s, 'runtime') || 'bun-typescript'}, model=${strTrim(s, 'model') || '(not configured)'}`); return
    }
    if (cmd.name === 'context' || cmd.name === 'usage' || cmd.name === 'history') {
      const s = this.runtime.sessionStatus(key)
      await this.reply(message, s
        ? `Session: ${s.id}\nTurns: ${s.turnCount}\nInput tokens: ${s.totalInputTokens}\nOutput tokens: ${s.totalOutputTokens}\nTotal tokens: ${s.totalInputTokens + s.totalOutputTokens}`
        : 'No channel session is active.')
      return
    }
    await this.reply(message, `Unsupported channel command: /${cmd.name}`)
  }

  private async runTurn(message: ChannelMessage, key: string, prompt: string): Promise<void> {
    await this.openSessionForTurn(key, message)
    const output: string[] = [], preview = this.startPreview(message), typing = this.startTyping(message)
    try {
      await this.runtime.submitTurn(key, prompt, event => {
        if (event.type === 'text_part') {
          const text = stringOrEmpty(event.payload.text)
          if (text) { preview?.push(text); output.push(text) }
        } else if (event.type === 'notification' && (strTrim(event.payload, 'level') || strTrim(event.payload, 'severity')) === 'error') {
          const msg = strTrim(event.payload, 'message') || strTrim(event.payload, 'body') || strTrim(event.payload, 'title')
          if (msg) output.push(msg)
        }
        const wait = extractWait(event, message.channelUserId)
        if (wait) this.holdForAnswer(message, key, wait, event.payload)
      })
    } catch (error) {
      await preview?.finish('(turn failed)'); throw error
    } finally { this.waits.delete(key); await typing.stop() }
    const response = output.join('').trim() || '(no response)'
    try { if (!((await preview?.finish(response)) ?? false)) await this.reply(message, response) } catch (error) {
      throw new ChannelTurnDeliveryError(message.channel, error)
    }
    await this.appendJournal(message, `[${message.channel}:${journalTarget(message)}] xerxes: ${sliceWithoutLoneSurrogate(sanitizeJournalOutput(response), JOURNAL_MAX)}`)
  }

  private holdForAnswer(message: ChannelMessage, key: string, wait: ChannelWait, payload: Readonly<Record<string, unknown>>): void {
    const stop = (text: string): void => { this.runtime.cancelTurn(key); void this.reply(message, text).catch(e => this.report(e, message)) }
    const needs = wait.kind === 'approval' ? 'an approval' : 'an answer'
    if (!this.interactions) { stop(`This turn needs ${needs} that this channel cannot give, so it was stopped.`); return }
    this.waits.set(key, wait)
    void this.reply(message, waitPrompt(wait, payload)).catch(error => {
      this.report(error, message)
      if (this.waits.get(key) !== wait) return
      this.waits.delete(key)
      stop(`This turn needs ${needs} but the request could not be delivered, so it was stopped.`)
    })
  }

  private async answerWait(message: ChannelMessage, key: string, wait: ChannelWait, cmd: ChannelCommand | undefined): Promise<void> {
    if (wait.requester !== undefined && message.channelUserId !== wait.requester) {
      await this.reply(message, 'Only the person who started this turn can answer it.'); return
    }
    if (!this.interactions) return
    if (wait.kind === 'approval') {
      if (cmd?.name !== 'approve' && cmd?.name !== 'deny') {
        await this.reply(message, 'A tool is waiting for approval. Reply /approve or /deny; /stop cancels the turn.'); return
      }
      const ok = this.interactions.respondPermission(wait.requestId, cmd.name === 'approve' ? 'approve' : 'reject')
      if (this.waits.get(key) === wait) this.waits.delete(key)
      await this.reply(message, !ok ? 'That approval is no longer waiting.' : cmd.name === 'approve' ? 'Approved.' : 'Denied.'); return
    }
    if (cmd && cmd.name !== 'answer') {
      await this.reply(message, 'A question is waiting. Reply with your answer; /stop cancels the turn.'); return
    }
    const text = (cmd ? cmd.arguments : message.text).trim()
    const answer = wait.options[/^\d+$/.test(text) ? Number.parseInt(text, 10) - 1 : -1] ?? text
    if (!answer || !this.interactions.respondQuestion(wait.requestId, { [wait.questionId]: answer })) {
      await this.reply(message, wait.options.length ? `That answer was not accepted. Choose one of:\n${numbered(wait.options)}` : 'That answer was not accepted.'); return
    }
    if (this.waits.get(key) === wait) this.waits.delete(key)
  }

  private async reply(message: ChannelMessage, text: string): Promise<void> {
    await this.channels.registry.send(createChannelMessage({
      channel: message.channel, direction: MessageDirection.OUTBOUND, metadata: message.metadata, text,
      ...(message.channelUserId === undefined ? {} : { channelUserId: message.channelUserId }),
      ...(message.platformMessageId === undefined ? {} : { replyTo: message.platformMessageId }),
      ...(message.roomId === undefined ? {} : { roomId: message.roomId }),
    }))
  }

  private cwdOpt(): { readonly cwd?: string } { return this.cwd === undefined ? {} : { cwd: this.cwd } }

  private async openSessionForTurn(key: string, message: ChannelMessage): Promise<void> {
    const now = validDate(this.clock())
    let wsPrompt: string | undefined
    if (this.workspace) try { wsPrompt = nonBlank((await this.workspace.loadContext()).prompt) } catch (e) { this.report(e, message) }
    const opts: OpenSessionOptions = { ...this.cwdOpt(), ...(wsPrompt ? { systemPromptAddendum: wsPrompt } : {}) }
    let prior = this.resetState.get(key) ?? await this.resumeSaved(key, opts, message)
    if (shouldReset(this.resetPolicy, { messageCount: (prior?.messageCount ?? 0) + 1, ...(prior ? { lastMessageAt: prior.lastMessageAt } : {}), now })) {
      this.runtime.evictSession(key); this.resetState.delete(key); prior = undefined
    }
    const session = await this.runtime.openSession(key, this.agentId, opts)
    await this.sessionIndex?.set(key, session.id)
    this.resetState.set(key, { lastMessageAt: now, messageCount: (prior?.messageCount ?? 0) + 1 })
  }

  private async resumeSaved(key: string, opts: OpenSessionOptions, message: ChannelMessage) {
    if (!this.sessionIndex || this.runtime.sessionStatus(key) !== undefined) return undefined
    const savedId = await this.sessionIndex.get(key)
    if (!savedId) return undefined
    let session: DaemonSession
    try { session = await this.runtime.openSession(key, this.agentId, { ...opts, resumeSessionId: savedId }) } catch (error) {
      if (!(error instanceof ValidationError)) throw error
      this.report(error, message); return undefined
    }
    return session.turnCount > 0 ? { lastMessageAt: new Date(session.lastActive), messageCount: session.turnCount } : undefined
  }

  private startTyping(message: ChannelMessage): Stoppable {
    const ch = this.channels.registry.get(message.channel)
    if (!isRecord(ch) || typeof ch.sendTyping !== 'function') return NO_TYPING
    const abort = new AbortController()
    const done = (async () => {
      while (!abort.signal.aborted) {
        try { await (ch.sendTyping as (r: string | undefined) => Promise<void>).call(ch, message.roomId) } catch (e) { this.report(e, message); return }
        await sleepUntilAbort(this.typingInterval, abort.signal)
      }
    })()
    return { stop: async () => { abort.abort(); await done } }
  }

  private startPreview(message: ChannelMessage): ChannelPreview | undefined {
    let enabled = false
    try { enabled = typeof this.streamPreviews === 'function' ? this.streamPreviews(message) : this.streamPreviews } catch (e) { this.report(e, message); return undefined }
    if (!enabled) return undefined
    const ch = this.channels.registry.get(message.channel), chatId = message.roomId ?? message.channelUserId
    if (!chatId || !isRecord(ch) || typeof ch.sendText !== 'function' || typeof ch.editText !== 'function') return undefined
    let interval = 1_000
    try { interval = positiveInteger(typeof this.previewInterval === 'function' ? this.previewInterval(message) : this.previewInterval, 'previewInterval') } catch (e) { this.report(e, message) }
    return new ChannelPreview(ch as unknown as EditableTextChannel, chatId, message.replyTo ?? message.platformMessageId, interval, e => this.report(e, message))
  }

  private async journalInbound(message: ChannelMessage): Promise<void> {
    const safe = scanContextContent(message.text, `${message.channel}:inbound`)
    await this.appendJournal(message, `[${message.channel}:${journalTarget(message)}] user ${message.channelUserId ?? ''}:\n~~~user\n${safe}\n~~~`)
  }

  private async appendJournal(message: ChannelMessage, entry: string): Promise<void> {
    if (!this.workspace) return
    try { await this.workspace.appendDailyNote(entry) } catch (e) { this.report(e, message) }
  }

  private report(error: unknown, message: ChannelMessage): void { try { this.onError?.(error, message) } catch { /* isolate callback */ } }
}

export class ChannelTurnDeliveryError extends Error {
  readonly cause: unknown; readonly retryInbound = false; readonly turnCompleted = true
  constructor(channel: string, cause: unknown) {
    super(`completed channel '${channel}' turn could not be delivered`, { cause }); this.name = new.target.name; this.cause = cause
  }
}

export class ChannelQueueFullError extends Error {
  constructor(channel: string, sessionKey: string, limit: number) {
    super(`channel '${channel}' session '${sessionKey}' has reached its pending message limit (${limit})`); this.name = new.target.name
  }
}

export class ChannelRoutingError extends Error {
  constructor(channel: string) {
    super(`channel '${channel}' message has no channelUserId or roomId; refusing to pool it into a shared session`); this.name = new.target.name
  }
}

export function channelSessionKey(message: ChannelMessage): string {
  const roomId = nonBlank(message.roomId) ?? ''
  return GROUP_TYPES.has(strMeta(message, 'chat_type').toLowerCase())
    ? `${message.channel}:chat:${roomId}:thread:${strMeta(message, 'thread_id') || 'main'}`
    : `${message.channel}:private:${nonBlank(message.channelUserId) ?? roomId}`
}

export const formatChannelPrompt = (message: ChannelMessage, text = message.text): string =>
  `[${message.channel} message]\nroom_id: ${message.roomId ?? ''}\nfrom_user_id: ${message.channelUserId ?? ''}\nthread_id: ${strMeta(message, 'thread_id')}\n\n${text}`

export const sanitizeJournalOutput = (text: string): string => redactOutboundText(text).trim()

interface ChannelCommand { readonly arguments: string; readonly name: string }
interface EditableTextChannel {
  editText(chatId: string, messageId: string, text: string): Promise<unknown>
  sendText(chatId: string, text: string, replyTo?: string): Promise<Readonly<Record<string, unknown>>>
}
interface Stoppable { stop(): Promise<void> }
const NO_TYPING: Stoppable = { async stop() {} }

/** Posts a placeholder and rate-limits editable previews with normalized-text deduplication. */
class ChannelPreview {
  private editQueue: Promise<void>
  private failed = false
  private lastEditedAt = 0
  private lastNormalized = ''
  private lastText = ''
  private messageId = ''
  private pendingText = ''
  private scheduled: ReturnType<typeof setTimeout> | undefined
  private truncatedScheduled = false

  constructor(
    private readonly channel: EditableTextChannel,
    private readonly chatId: string,
    replyTo: string | undefined,
    private readonly interval: number,
    private readonly report: (error: unknown) => void,
  ) {
    this.editQueue = channel.sendText(chatId, '...', replyTo)
      .then(res => { this.messageId = stringOrEmpty(recordValue(res.result).message_id) || stringOrEmpty(res.message_id) })
      .catch(error => { this.failed = true; report(error) })
  }

  push(text: string): void {
    if (!text || this.failed) return
    this.pendingText += text
    if (this.truncatedScheduled && this.pendingText.length > MAX_PREVIEW_CHARS) return
    const proposed = previewText(this.pendingText)
    if (!proposed || normPreview(proposed) === this.lastNormalized) return
    if (this.pendingText.length > MAX_PREVIEW_CHARS) this.truncatedScheduled = true
    if (this.scheduled !== undefined) return
    const delay = Math.max(0, this.interval - (this.lastEditedAt ? Date.now() - this.lastEditedAt : 0))
    this.scheduled = setTimeout(() => { this.scheduled = undefined; this.enqueueEdit(false) }, delay)
  }

  async finish(text: string): Promise<boolean> {
    if (this.scheduled !== undefined) { clearTimeout(this.scheduled); this.scheduled = undefined }
    const [head = '', ...rest] = text.length <= MAX_PREVIEW_CHARS ? [text] : chunkText(text, MAX_PREVIEW_CHARS)
    this.pendingText = head
    this.enqueueEdit(true)
    await this.editQueue
    if (this.failed || !this.messageId || this.lastText !== head) return false
    for (const chunk of rest) await this.channel.sendText(this.chatId, chunk)
    return true
  }

  private enqueueEdit(final: boolean): void {
    const proposed = previewText(this.pendingText)
    if (!proposed || proposed === this.lastText || (!final && normPreview(proposed) === this.lastNormalized)) return
    this.editQueue = this.editQueue.then(async () => {
      if (this.failed || !this.messageId) return
      const cur = previewText(this.pendingText)
      if (!cur || cur === this.lastText || (!final && normPreview(cur) === this.lastNormalized)) return
      try {
        await this.channel.editText(this.chatId, this.messageId, cur)
        this.lastText = cur; this.lastNormalized = normPreview(cur); this.lastEditedAt = Date.now()
      } catch (error) { this.failed = true; this.report(error) }
    })
  }
}

function extractWait(event: DaemonEvent, requester: string | undefined): ChannelWait | undefined {
  if (event.type === 'approval_request') {
    const id = strTrim(event.payload, 'id') || strTrim(event.payload, 'request_id')
    return id ? { kind: 'approval', requestId: id, requester } : undefined
  }
  if (event.type !== 'question_request') return undefined
  const id = strTrim(event.payload, 'id'), item = firstQuestion(event.payload)
  return id && item ? {
    kind: 'question', requestId: id, questionId: strTrim(item, 'id') || 'answer',
    options: Array.isArray(item.options) ? item.options.filter((o): o is string => typeof o === 'string') : [], requester,
  } : undefined
}

const firstQuestion = (p: Readonly<Record<string, unknown>>): Readonly<Record<string, unknown>> | undefined => {
  const f: unknown = Array.isArray(p.questions) ? p.questions[0] : undefined
  return isRecord(f) ? f : undefined
}

function waitPrompt(wait: ChannelWait, p: Readonly<Record<string, unknown>>): string {
  if (wait.kind === 'approval') {
    const action = strTrim(p, 'description') || strTrim(p, 'tool_name') || strTrim(p, 'name') || 'a tool call'
    return `Approval needed: ${sliceWithoutLoneSurrogate(action, JOURNAL_MAX)}\nReply /approve to allow it or /deny to refuse; /stop cancels the turn.`
  }
  const q = strTrim(firstQuestion(p) ?? {}, 'question')
  return [q, ...(wait.options.length ? [numbered(wait.options)] : []), wait.options.length ? 'Reply with your answer or its number; /stop cancels the turn.' : 'Reply with your answer; /stop cancels the turn.'].join('\n')
}

function parseCmd(text: string): ChannelCommand | undefined {
  const raw = text.trim()
  if (!raw.startsWith('/')) return undefined
  const [head, ...tail] = raw.slice(1).trim().split(/\s+/)
  const name = head?.toLowerCase().replace(/@.*$/, '')
  return name ? { name: name === 'xerxes' ? 'ask' : name, arguments: tail.join(' ').trim() } : undefined
}

const previewText = (t: string): string => (t.length <= MAX_PREVIEW_CHARS ? t : sliceWithoutLoneSurrogate(t, MAX_PREVIEW_CHARS - TRUNC_MARKER.length) + TRUNC_MARKER)
const normPreview = (t: string): string => t.replace(/\r\n?/g, '\n').trim()
const numbered = (opts: readonly string[]): string => opts.map((o, i) => `${i + 1}. ${o}`).join('\n')
const journalTarget = (m: ChannelMessage): string => m.roomId ?? m.channelUserId ?? ''
const strTrim = (p: Readonly<Record<string, unknown>>, k: string): string => stringOrEmpty(p[k]).trim()
const strMeta = (m: ChannelMessage, k: string): string => strTrim(m.metadata, k)
function validDate(value: Date): Date { if (!Number.isFinite(value.getTime())) throw new TypeError('clock must return a valid Date'); return value }
