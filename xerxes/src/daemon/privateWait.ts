// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * A person who waits on the slow model of this computer gets a choice after about a minute: keep waiting, let the
 * cloud model read the files this once, or stop. The question comes from Xerxes, never from a model, it stands beside
 * the work instead of holding it up, and it goes away by itself when the work is done.
 */

import { basename } from 'node:path'

import type { DaemonQuestion } from './interactions.js'

export const PRIVATE_WAIT_ASK_MS = 60_000
/** After "keep waiting". Asking every minute would be a nuisance. */
export const PRIVATE_WAIT_AGAIN_MS = 180_000

/** One piece of private work under way on the model of this computer. */
export interface PrivateWork {
  readonly id: string
  readonly title: string
  readonly startedAt: number
  /** Files it was given that a cloud model may not open. */
  readonly files: readonly string[]
}

export interface PrivateWaitPorts {
  /** The private work of this chat that still runs. */
  running(chatId: string): readonly PrivateWork[]
  /** Settles once none of these runs any more. */
  finished(ids: readonly string[]): Promise<unknown>
  ask(chatId: string, question: DaemonQuestion, signal: AbortSignal): Promise<string>
  /** Lets the cloud model of this chat read these files for the message it works on. */
  lend(chatId: string, files: readonly string[]): void
  stop(id: string): void
  reportError(error: unknown): void
  /** The message this chat works on. The person's wait is counted anew for each. */
  turnOf?(chatId: string): string | undefined
  readonly now?: () => number
  readonly askAfterMs?: number
  readonly askAgainMs?: number
}

export const KEEP_WAITING = 'Keep waiting'
export const STOP_STEP = 'Stop this step'
export const letCloudRead = (count: number): string => `Let the cloud model read ${count === 1 ? 'it' : 'them'} this once`

const quoted = (files: readonly string[]): string => {
  const names = files.slice(0, 3).map(f => `“${basename(f)}”`), more = files.length - names.length
  if (more > 0) return `${names.join(', ')} and ${more} more`
  return names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`
}
const minutes = (ms: number): string => { const n = Math.max(1, Math.round(ms / 60_000)); return n === 1 ? 'about a minute' : `about ${n} minutes` }

const filesOf = (work: readonly PrivateWork[]): string[] => [...new Set(work.flatMap(w => w.files))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))

export function waitQuestion(work: readonly PrivateWork[], waitedMs: number): DaemonQuestion {
  const files = filesOf(work), on = files.length ? quoted(files) : work.length === 1 && work[0]!.title ? `“${work[0]!.title}”` : 'the private part'
  return {
    question: `The model on this computer is still working on ${on} (${minutes(waitedMs)} so far). What would you like to do?`,
    options: [KEEP_WAITING, ...(files.length ? [letCloudRead(files.length)] : []), STOP_STEP], allowFreeform: false,
  }
}

interface ChatWait {
  waiting: number
  card: Promise<void> | undefined
  turn: string | undefined
  /** How long the person has waited on private work in this message, over all its pieces, and when that was last counted. */
  waited: number
  countedAt: number | undefined
  /** They said to go on waiting, and until when that holds. */
  keepUntil: number
  /** No question before then. */
  quietUntil: number
  /** There is no one to ask. */
  alone: boolean
}

export class PrivateWait {
  private readonly chats = new Map<string, ChatWait>()
  /** What the person decided about a piece of work, for the model that waits on it. */
  private readonly decisions = new Map<string, string>()
  constructor(private readonly ports: PrivateWaitPorts) {}

  /** The model of this chat now waits on agents. Call the result when it stops waiting. */
  begin(chatId: string): () => void {
    const turn = this.ports.turnOf?.(chatId), known = this.chats.get(chatId)
    const chat = known !== undefined && (known.waiting > 0 || known.turn === turn) ? known : { waiting: 0, card: undefined, turn, waited: 0, countedAt: undefined, keepUntil: 0, quietUntil: 0, alone: false }
    this.chats.delete(chatId); this.chats.set(chatId, chat)
    while (this.chats.size > 200) this.chats.delete(this.chats.keys().next().value!)
    chat.waiting += 1; chat.countedAt ??= this.now()
    const timer = setInterval(() => this.look(chatId, chat), Math.min(1_000, this.askAfterMs))
    timer.unref?.()
    let done = false
    return () => {
      if (done) return
      done = true; clearInterval(timer); chat.waiting -= 1
      if (chat.waiting === 0) chat.countedAt = undefined
    }
  }

  /** Whether the person is being asked, or said to go on waiting: then the wait does not end just because its time is up. */
  holds(chatId: string): boolean {
    const chat = this.chats.get(chatId)
    if (chat === undefined) return false
    return this.ports.running(chatId).length > 0 && (chat.card !== undefined || this.now() < chat.keepUntil)
  }

  decision(id: string): string | undefined { return this.decisions.get(id) }

  private get askAfterMs(): number { return this.ports.askAfterMs ?? PRIVATE_WAIT_ASK_MS }
  private now(): number { return (this.ports.now ?? Date.now)() }

  private look(chatId: string, chat: ChatWait): void {
    const work = this.ports.running(chatId), now = this.now()
    if (work.length && chat.countedAt !== undefined) chat.waited += now - chat.countedAt
    chat.countedAt = work.length ? now : undefined
    if (!work.length || chat.card !== undefined || chat.alone || now < chat.quietUntil) return
    // A job in several short pieces is one long wait to the person.
    const waited = Math.max(chat.waited, now - Math.min(...work.map(w => w.startedAt)))
    if (waited < this.askAfterMs) return
    chat.card = this.ask(chatId, chat, work, waited).catch(error => this.ports.reportError(error)).finally(() => { chat.card = undefined; chat.quietUntil = Math.max(chat.quietUntil, this.now() + this.askAfterMs) })
  }

  private async ask(chatId: string, chat: ChatWait, work: readonly PrivateWork[], waited: number): Promise<void> {
    const over = new AbortController(), ids = work.map(w => w.id)
    void this.ports.finished(ids).then(() => over.abort(), () => over.abort())
    let answer: string
    try { answer = await this.ports.ask(chatId, waitQuestion(work, waited), over.signal) }
    // No one to ask, or the turn is over: the work goes on as it would have.
    catch (error) { chat.alone = true; throw error }
    if (over.signal.aborted) return
    const files = filesOf(work)
    if (answer === STOP_STEP) this.settle(ids, 'The person stopped this step. Do not start it again. Finish what does not depend on it and say in one line what is missing.')
    else if (files.length && answer === letCloudRead(files.length)) {
      this.ports.lend(chatId, files)
      this.settle(ids, `The person did not want to wait and lets you read ${files.map(f => JSON.stringify(f)).join(', ')} yourself, for this message only. Open ${files.length === 1 ? 'it' : 'them'} with ReadFile or XlsxReader; commands and searches still cannot reach the folder. Do this step yourself now, without another local agent.`)
    } else chat.keepUntil = chat.quietUntil = this.now() + (this.ports.askAgainMs ?? PRIVATE_WAIT_AGAIN_MS)
  }

  private settle(ids: readonly string[], decision: string): void {
    for (const id of ids) { this.decisions.set(id, decision); this.ports.stop(id) }
    while (this.decisions.size > 200) this.decisions.delete(this.decisions.keys().next().value!)
  }
}
