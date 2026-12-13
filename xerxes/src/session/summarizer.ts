// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SessionRecord } from './models.js'

export interface SessionSummaryOptions {
  readonly agentIds?: readonly string[]
  readonly charCount?: number
  readonly keyActions?: readonly string[]
  readonly outcome?: 'failure' | 'mixed' | 'success' | 'unknown'
  readonly sessionId: string
  readonly synopsis?: string
  readonly title?: string
  readonly turnCount?: number
}

export class SessionSummary {
  agentIds: string[]
  charCount: number
  keyActions: string[]
  outcome: 'failure' | 'mixed' | 'success' | 'unknown'
  sessionId: string
  synopsis: string
  title: string
  turnCount: number

  constructor(o: SessionSummaryOptions) {
    this.sessionId = o.sessionId
    this.title = o.title ?? ''
    this.synopsis = o.synopsis ?? ''
    this.keyActions = [...(o.keyActions ?? [])]
    this.outcome = o.outcome ?? 'unknown'
    this.turnCount = o.turnCount ?? 0
    this.agentIds = [...(o.agentIds ?? [])]
    this.charCount = o.charCount ?? 0
  }

  toRecord(): Record<string, unknown> {
    return {
      session_id: this.sessionId, title: this.title, synopsis: this.synopsis,
      key_actions: [...this.keyActions], outcome: this.outcome, turn_count: this.turnCount,
      agent_ids: [...this.agentIds], char_count: this.charCount,
    }
  }
}

export interface SessionSummarizerOptions { readonly llmClient?: (prompt: string) => string }

export class SessionSummarizer {
  private readonly llmClient: ((prompt: string) => string) | undefined
  constructor(options: SessionSummarizerOptions = {}) { this.llmClient = options.llmClient }

  summarize(session: SessionRecord): SessionSummary {
    const turns = session.turns
    const draft = deriveSynopsis(session)
    let synopsis = draft
    if (this.llmClient && turns.length > 0) {
      try {
        const recent = turns.slice(-3).map(t => `- USER: ${t.prompt.slice(0, 120)} | AGENT: ${(t.responseContent ?? '').slice(0, 120)}`).join('\n')
        synopsis = this.llmClient(
          'Rewrite this session synopsis as 1-3 short, neutral sentences. Preserve all factual claims; do not invent details.\n\n'
          + `Draft:\n${draft}\n\nRecent turns (newest last):\n${recent}`,
        ).trim() || draft
      } catch { synopsis = draft }
    }
    const prompt = turns[0]?.prompt.trim()
    const words = prompt ? prompt.split(/\s+/) : []
    const title = !prompt ? `Session ${session.sessionId.slice(0, 8)}` : words.length > 12 ? `${words.slice(0, 10).join(' ')}…` : prompt.slice(0, 80)
    const outcome = turns.length === 0 ? 'unknown' : turns.every(t => t.status === 'success') ? 'success' : turns.every(t => t.status !== 'success') ? 'failure' : 'mixed'
    const keyActions = [...new Set(turns.flatMap(t => t.toolCalls.map(c => c.toolName)).filter(Boolean))]
    const agentIds = [...new Set(turns.map(t => t.agentId).filter((a): a is string => Boolean(a)))]
    const charCount = turns.reduce((n, t) => n + t.prompt.length + (t.responseContent?.length ?? 0), 0)
    return new SessionSummary({ sessionId: session.sessionId, title, synopsis, keyActions, outcome, turnCount: turns.length, agentIds, charCount })
  }
}

function deriveSynopsis(session: SessionRecord): string {
  const turns = session.turns
  if (turns.length === 0) return 'Empty session.'
  const firstPrompt = turns[0]?.prompt.trim() ?? ''
  let lastResponse = ''
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    if (turns[i]!.responseContent) { lastResponse = turns[i]!.responseContent!.trim(); break }
  }
  const toolCount = turns.reduce((n, t) => n + t.toolCalls.length, 0)
  const parts: string[] = []
  if (firstPrompt) parts.push(`User asked: "${truncate(firstPrompt, 120)}".`)
  parts.push(toolCount > 0 ? `Agent used ${toolCount} tool call(s) across ${turns.length} turn(s).` : `Agent answered in ${turns.length} turn(s) without tools.`)
  if (lastResponse) parts.push(`Final answer: "${truncate(lastResponse, 200)}".`)
  return parts.join(' ')
}

function truncate(value: string, length: number): string {
  const collapsed = value.split(/\s+/).filter(Boolean).join(' ')
  return collapsed.length <= length ? collapsed : `${collapsed.slice(0, length - 1).trimEnd()}…`
}
