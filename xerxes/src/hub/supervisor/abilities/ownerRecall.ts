// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { maskMemory, memoryTextProblem, sensitiveMemory } from '../../../client/superagentRedaction.js'
import { messageToWire, type SupervisorThreads, type ThreadMessage, type ThreadRecord, type UserPrincipal } from '../threads.js'
import type { SupervisorTurnState } from '../tools.js'
import { extractMemoryCandidates } from './autoDistill.js'
import { indexableWords, normalizedMemory } from './memoryPrivacy.js'
import type { OperatorMemoryPutInput, SupervisorOperatorMemory } from './operatorMemory.js'
import { historyContext, historyTerms, OwnerHistory, type MemoryTurn } from './ownerHistory.js'
import { sharedMemoryContext } from './sharedMemory.js'

export const PRIVATE_MEMORY_TOOLS = new Set(['memory_put', 'memory_remove', 'memory_search', 'owner_message_search'])
const explicit = (text: string) => /\b(?:remember|save|keep in mind|note that|don.t forget|do not forget)\b/i.test(text)

/** The owner asks to drop a note, or says it is wrong or was misheard. */
const disowns = (text: string) => /\b(?:forget|delete|remove|wrong|incorrect|untrue|mistake|misheard|misunderstood|not (?:true|right|correct)|isn.t (?:true|right|correct)|(?:never|didn.t|did not) (?:say|said|mean|meant)|what do you mean)\b/i.test(text)

interface Prepared {
  readonly turn?: MemoryTurn
  readonly context: string
  readonly readNotes?: true
  readonly recent: (message: ThreadMessage) => ThreadMessage[]
}

function masked(message: ThreadMessage, raw = message.text): ThreadMessage[] {
  const text = maskMemory(raw)
  return !text ? [] : [text === message.text ? message : { ...message, text }]
}

// Preserve the actual spelling in the transcript. Partial words and a quote
// from a different turn cannot establish that the owner said something.
function excerpt(text: string, value: string): string | undefined {
  const quote = value.trim().replace(/[.!]+$/, '')
  if (!quote) return
  const i = text.toLowerCase().indexOf(quote.toLowerCase())
  if (i < 0 || /[\p{L}\p{N}]/u.test(text[i - 1] ?? '') || /[\p{L}\p{N}]/u.test(text[i + quote.length] ?? '')) return
  return text.slice(i, i + (text.slice(i).toLowerCase().startsWith(value.toLowerCase()) ? value.length : quote.length))
}

export class OwnerRecall {
  readonly history: OwnerHistory

  constructor(db: Database, private readonly notes: SupervisorOperatorMemory, private readonly isOwner: (id: string) => boolean,
    private readonly report: (error: unknown) => void, private readonly local: boolean) {
    this.history = new OwnerHistory(db, report)
  }

  private privateOwner(thread: ThreadRecord, user: UserPrincipal): boolean {
    return thread.kind === 'private' && thread.id.startsWith('private-') && thread.ownerId === user.id && user.hubOwner && this.isOwner(user.id)
  }

  private direct(m: ThreadMessage, user: UserPrincipal): boolean {
    return m.role === 'user' && m.authorId === user.id && !m.origin && !m.causalMessageId &&
      (!m.audience || (m.audience.length === 1 && m.audience[0] === user.id)) && indexableWords(m.text)
  }

  // Called once after a successful, non-duplicate submit, even when a model
  // is unavailable. A failed write must never fail or retry the submit.
  // Automatic saving is local-Superagent only, as before; a Hub supervisor
  // saves memory only when the model calls memory_put for the owner.
  capture(threads: SupervisorThreads, thread: ThreadRecord, user: UserPrincipal, m: ThreadMessage): void {
    try {
      if (!this.local || !this.privateOwner(thread, user) || !this.direct(m, user) || sensitiveMemory(m.text)) return
      for (const candidate of extractMemoryCandidates(m.text)) {
        this.notes.remember(user.id, { ...candidate, source: explicit(candidate.text) ? 'owner' : 'observed' }, m)
      }
    } catch (error) {
      this.report(error)
      try {
        const { message } = threads.append({ threadId: thread.id, role: 'system', causalMessageId: m.id,
          text: 'I received your message but couldn’t save a memory. Check Settings → Personalization for space.' })
        threads.emit(thread.id, 'supervisor.thread_event', { message: messageToWire(message) })
      } catch (noticeError) { this.report(noticeError) }
    }
  }

  async prepare(thread: ThreadRecord, user: UserPrincipal, stored: readonly ThreadMessage[], current: ThreadMessage | undefined): Promise<Prepared> {
    const empty: Prepared = { context: '', recent: m => masked(m) }
    if (thread.kind !== 'private' || !thread.id.startsWith('private-')) return empty
    const failClosed: Prepared = { context: '', recent: m => m.id === current?.id ? masked(m) : [] }
    try {
      const owner = user.id
      if (!this.privateOwner(thread, user)) return empty
      if (stored.some(m => (m.role === 'user' && m.authorId !== owner) || m.audience?.some(id => id !== owner))) {
        return { context: '', recent: m => m.role === 'user' && (m.authorId !== owner || m.id === current?.id) ? masked(m) : [] }
      }
      const ignored = this.notes.sources.suppression(owner)
      const recent = (m: ThreadMessage) => {
        try { return masked(m, ignored.recent(m)) }
        catch (error) { this.report(error); return failClosed.recent(m) }
      }
      const context: string[] = []
      const turn = current && this.direct(current, user) && ignored.history(current) === current.text
        ? { message: current, window: new Set(stored.map(m => m.id)), texts: new Set(stored.map(m => m.text)) } : undefined
      if (turn) {
        const query = maskMemory(turn.message.text, true)
        try { context.push(historyContext(this.history.search(owner, turn, query, 4, ignored.history).hits)) }
        catch (error) { this.report(error) }
        if (this.local) {
          try {
            const shared = sharedMemoryContext(historyTerms(query), ignored.text)
            context.push(await Promise.race([shared, Bun.sleep(50).then(() => '')]))
          } catch (error) { this.report(error) }
        }
      }
      if (!this.isOwner(owner)) return failClosed
      try { context.push(this.notes.context(owner)) } catch (error) { this.report(error) }
      return { ...(turn && !sensitiveMemory(turn.message.text) ? { turn } : {}), readNotes: true, context: context.filter(Boolean).join('\n'), recent }
    } catch (error) { this.report(error); return failClosed }
  }

  requireRead(state: SupervisorTurnState): void {
    if (!state.readNotes || !state.requester.hubOwner || !this.isOwner(state.requester.id) ||
        state.othersInContext !== false || !state.threadId.startsWith('private-')) {
      throw new Error('Memory requires the current owner’s private thread.')
    }
  }

  requireTurn(state: SupervisorTurnState): MemoryTurn {
    this.requireRead(state)
    const turn = state.memoryTurn
    if (!turn || state.trigger !== undefined || turn.message.threadId !== state.threadId ||
        turn.message.id !== state.causalMessageId || !this.direct(turn.message, state.requester) || sensitiveMemory(turn.message.text) ||
        this.notes.sources.suppression(state.requester.id).history(turn.message) !== turn.message.text) throw new Error('Memory requires a private message from the current owner.')
    return turn
  }

  search(state: SupervisorTurnState, query: string, limit: number) {
    const owner = state.requester.id
    return this.history.search(owner, this.requireTurn(state), query, limit, this.notes.sources.suppression(owner).history)
  }

  remove(state: SupervisorTurnState, key: string) {
    const { message } = this.requireTurn(state)
    if (!disowns(message.text)) throw new Error('Deleting a note requires the owner to ask for it or say the note is wrong.')
    return { removed: this.notes.remove(state.requester.id, key) }
  }

  put(state: SupervisorTurnState, input: OperatorMemoryPutInput) {
    const { message } = this.requireTurn(state)
    if (memoryTextProblem(input.text) || (input.quote !== undefined && memoryTextProblem(input.quote))) {
      throw new Error('Only safe, plain-language memories and quotes are allowed.')
    }
    const proof = excerpt(message.text, input.quote ?? input.text)
    const literal = proof !== undefined && normalizedMemory(proof) === normalizedMemory(input.text)
    const captured = proof && extractMemoryCandidates(message.text).find(c =>
      normalizedMemory(c.text).includes(normalizedMemory(proof)))
    const { quote: _requested, ...note } = input
    const result = this.notes.remember(state.requester.id, {
      ...note, ...(literal && captured ? { text: captured.text } : {}),
      ...(!literal ? { reading: true, ...(proof ? { quote: proof } : {}) } : {}),
      source: proof && explicit(message.text) ? 'owner' : 'observed',
    }, message, captured ? captured.key : undefined)
    if (!result) throw new Error('This note was forgotten or protected by the owner.')
    return { key: result.key, saved: true }
  }
}
