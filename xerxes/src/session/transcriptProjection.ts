// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { TranscriptEvent, TranscriptEventMessage } from './transcriptEventLog.js'

export interface ProjectedTool {
  readonly arguments: Readonly<Record<string, unknown>>
  readonly callId: string
  readonly name: string
  readonly ok?: boolean
  readonly result?: unknown
  readonly status: 'running' | 'completed'
}
export interface ProjectedTurn {
  readonly context?: Readonly<Record<string, unknown>>
  readonly ended: boolean
  readonly mode?: string
  readonly policies: readonly Readonly<Record<string, unknown>>[]
  readonly request?: Readonly<Record<string, unknown>>
  readonly stopReason?: string
  readonly tools: readonly ProjectedTool[]
  readonly turnId: string
  readonly usage?: Readonly<Record<string, number>>
}
export interface TranscriptProjection {
  readonly lastSequence: number
  readonly messages: readonly TranscriptEventMessage[]
  readonly turns: readonly ProjectedTurn[]
}

type MutableTool = { -readonly [K in keyof ProjectedTool]: ProjectedTool[K] }
type MutableTurn = {
  context?: Readonly<Record<string, unknown>>; ended: boolean; mode?: string
  policies: Readonly<Record<string, unknown>>[]; request?: Readonly<Record<string, unknown>>
  stopReason?: string; tools: MutableTool[]; turnId: string; usage?: Readonly<Record<string, number>>
}

export function projectTranscriptEvents(input: readonly TranscriptEvent[]): TranscriptProjection {
  const current = input.filter(ev => ev.sequence !== undefined).sort((a, b) => a.sequence! - b.sequence!)
  let expected = current[0]?.sequence ?? 0
  const seen = new Set<number>()
  for (const ev of current) {
    const seq = ev.sequence!
    if (seen.has(seq)) throw new Error(`duplicate transcript event sequence ${seq}`)
    if (seq !== expected) throw new Error(`transcript event sequence gap: expected ${expected}, received ${seq}`)
    seen.add(seq); expected += 1
  }
  const messages: TranscriptEventMessage[] = []
  const turns = new Map<string, MutableTurn>()
  for (const ev of current) {
    if (ev.type === 'message_appended') {
      if (ev.index === messages.length) messages.push(ev.message)
      continue
    }
    let turn = turns.get(ev.turnId)
    if (!turn) { turn = { ended: false, policies: [], tools: [], turnId: ev.turnId }; turns.set(ev.turnId, turn) }
    switch (ev.type) {
      case 'turn_started': if (ev.details.mode !== undefined) turn.mode = ev.details.mode; break
      case 'request_prepared': turn.request = { ...ev.details }; break
      case 'context_composed': turn.context = { ...ev.details }; break
      case 'policy_decided': turn.policies.push({ ...ev.details }); break
      case 'tool_started': turn.tools.push({ ...ev.details, status: 'running' }); break
      case 'tool_completed': {
        for (let i = turn.tools.length - 1; i >= 0; i -= 1) {
          if (turn.tools[i]!.callId !== ev.details.callId) continue
          const tool = turn.tools[i]!
          tool.status = 'completed'; tool.ok = ev.details.ok
          if ('result' in ev.details) tool.result = ev.details.result
          break
        }
        break
      }
      case 'turn_completed':
        turn.ended = true; turn.stopReason = ev.details.stopReason
        if (ev.details.usage !== undefined) turn.usage = { ...ev.details.usage }
        break
    }
  }
  return { lastSequence: current.at(-1)?.sequence ?? 0, messages, turns: [...turns.values()] }
}
