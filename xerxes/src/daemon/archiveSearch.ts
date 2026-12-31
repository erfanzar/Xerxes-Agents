// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SessionSearchPort, SessionSearchRequest } from '../tools/agentMetaTools.js'
import type { JsonObject } from '../types/toolCalls.js'
import { stripTurnContext } from '../context/assembly.js'
import { ArchiveHistory, searchableHistory } from './archiveHistory.js'
import type { DaemonSession } from './runtime.js'

type Message = DaemonSession['messages'][number]
const SNIPPET_RADIUS = 240, MAX_SNIPPET_CHARS = 1_200, MAX_HITS = 25

export interface ArchiveSearchPortOptions {
  readonly liveMessages: (sessionId: string) => readonly Message[] | undefined
  readonly archivePath: (sessionId: string) => string | undefined
  readonly archive?: ArchiveHistory
}

const formatSnippet = (text: string, at: number): string => {
  if (text.length <= MAX_SNIPPET_CHARS) return text
  const start = Math.max(0, at - SNIPPET_RADIUS), end = Math.min(text.length, start + MAX_SNIPPET_CHARS)
  return `${start > 0 ? '…' : ''}${text.slice(start, end)}${end < text.length ? '…' : ''}`
}

function messageText(message: Message): string {
  const parts: string[] = [], content = message.content as unknown
  if (typeof content === 'string') parts.push(content)
  else if (Array.isArray(content)) {
    for (const p of content) {
      if (typeof p === 'string') parts.push(p)
      else if (p && typeof p === 'object' && typeof (p as { text?: unknown }).text === 'string') parts.push((p as { text: string }).text)
    }
  }
  const calls = (message as { tool_calls?: unknown }).tool_calls
  if (Array.isArray(calls)) {
    for (const c of calls) {
      const fn = c && typeof c === 'object' ? (c as { function?: { name?: unknown; arguments?: unknown } }).function : undefined
      if (fn) parts.push(`${String(fn.name ?? '')}(${typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments ?? '')})`)
    }
  }
  return parts.join('\n')
}

export function archiveSessionSearchPort(options: ArchiveSearchPortOptions): SessionSearchPort {
  const archive = options.archive ?? new ArchiveHistory()
  return {
    async search(request: SessionSearchRequest): Promise<JsonObject> {
      const sessionId = request.sessionId ?? request.callerSessionId
      if (!sessionId) return { error: 'no session to search: this call has no session', hits: [] }
      if (request.callerSessionId && sessionId !== request.callerSessionId) return { error: 'only the current session can be searched', hits: [] }
      const live = options.liveMessages(sessionId)
      if (!live) return { error: `session ${sessionId} is not open`, hits: [] }
      const terms = [...new Set(request.query.toLowerCase().split(/\s+/).filter(Boolean))]
      if (!terms.length) return { query: request.query, count: 0, hits: [] }
      const archived = await archive.archived(options.archivePath(sessionId)), history = searchableHistory(archived?.messages ?? [], live)
      const scored: { index: number; score: number; text: string; first: number }[] = []
      history.messages.forEach((message, index) => {
        const text = message.role === 'user' ? stripTurnContext(messageText(message)) : messageText(message)
        if (!text) return
        const lower = text.toLowerCase()
        let score = 0, first = -1
        for (const term of terms) {
          let at = lower.indexOf(term)
          if (at < 0) return
          if (first < 0 || at < first) first = at
          let count = 0
          while (at >= 0 && count < 20) { count += 1; at = lower.indexOf(term, at + term.length) }
          score += 1 + Math.log2(count)
        }
        if (score > 0) scored.push({ index, score, text, first })
      })
      scored.sort((a, b) => b.score - a.score || b.index - a.index)
      return {
        query: request.query, session_id: sessionId, searched_messages: history.messages.length,
        archived_messages: archived?.messages.length ?? 0, count: scored.length,
        hits: scored.slice(0, Math.min(MAX_HITS, request.limit)).map(hit => {
          const msg = history.messages[hit.index]!
          return {
            position: hit.index, role: msg.role,
            ...(msg.role === 'tool' && typeof msg.tool_call_id === 'string' && msg.tool_call_id ? { tool_call_id: msg.tool_call_id } : {}),
            in_context: history.inContext[hit.index] ?? false, snippet: formatSnippet(hit.text, hit.first), chars: hit.text.length,
          }
        }),
      }
    },
  }
}
