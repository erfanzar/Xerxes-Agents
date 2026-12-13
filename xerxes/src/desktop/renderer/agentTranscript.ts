// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Subagent conversation transcript folding: saved `subagent.inspect` pages + live `subagent_event` tail. */

import { isPlainObject, str } from '../../client/wireSchema.js'
import { BlockBuilder } from './blocks.js'
import { historyBlocks, readHistoryPage, type HistoryPage } from './history.js'
import type { Block, ToolItem } from './types.js'

export type HistoryAction = HistoryPage['actions'][number]
export const AGENT_HISTORY_PAGE = 100
const MAX_LIVE_EVENTS = 400
const UNANSWERED = 'Turn ended before a tool result was received'
const LIVE_TYPES = new Set(['turn_begin', 'turn_end', 'think_part', 'text_part', 'tool_call', 'tool_result'])

const recOf = (v: unknown): Record<string, unknown> => (isPlainObject(v) ? v : {})
const textOf = (v: unknown): string => str(v) ?? ''

export type AgentHistoryRead =
  | { readonly kind: 'unsupported' }
  | { readonly kind: 'unavailable'; readonly note: string }
  | { readonly kind: 'page'; readonly page: HistoryPage; readonly clipped: boolean }

export function readAgentHistory(result: Readonly<Record<string, unknown>>): AgentHistoryRead {
  if (!('history' in result) || result.history === undefined) return { kind: 'unsupported' }
  if (result.history === null) return { kind: 'unavailable', note: textOf(result.history_note) || 'This agent did not save its conversation.' }
  const page = readHistoryPage(result.history)
  return page ? { kind: 'page', page, clipped: recOf(result.history).clipped === true } : { kind: 'unsupported' }
}

export interface AgentHistoryState {
  readonly actions: readonly HistoryAction[]; readonly before: string | null; readonly more: boolean; readonly clipped: boolean
}

const actionIndex = (id: string): number => { const v = Number.parseInt(id, 10); return Number.isFinite(v) ? v : -1 }

export function refreshAgentHistory(previous: AgentHistoryState | null, page: HistoryPage, clipped: boolean): AgentHistoryState {
  const first = page.actions[0]
  const fresh: AgentHistoryState = { actions: [...page.actions], before: page.before, more: page.has_more, clipped }
  if (!previous || !page.has_more || !first) return fresh
  const at = previous.actions.findIndex(a => a.id === first.id)
  const prefix = at >= 0 ? previous.actions.slice(0, at) : previous.actions.filter(a => actionIndex(a.id) < actionIndex(first.id))
  return prefix.length ? { actions: [...prefix, ...page.actions], before: previous.before, more: previous.more, clipped: previous.clipped || clipped } : fresh
}

export function prependAgentHistory(state: AgentHistoryState, page: HistoryPage, clipped: boolean): AgentHistoryState {
  const loaded = new Set(state.actions.map(a => a.id))
  return { actions: [...page.actions.filter(a => !loaded.has(a.id)), ...state.actions], before: page.before, more: page.has_more, clipped: state.clipped || clipped }
}

export function agentHistoryBlocks(actions: readonly HistoryAction[], ids: Map<string, number>, active: boolean): Block[] {
  return historyBlocks({ actions: [...actions], before: null, has_more: false }, ids).map(block => {
    if (block.kind !== 'tools' || !block.items.some(i => i.error === UNANSWERED)) return block
    const items = block.items.map((item): ToolItem => {
      if (item.error !== UNANSWERED) return item
      if (!active) return { ...item, error: 'The agent stopped before this call returned a result.' }
      const { error: _e, ...rest } = item
      return { ...rest, state: 'working' }
    })
    return { ...block, items, running: items.some(i => i.state === 'working') }
  })
}

export interface AgentLiveEvent { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }

export function agentLiveEventOf(envelope: Readonly<Record<string, unknown>>, agentId: string, depth = 0): AgentLiveEvent | null {
  if (depth > 32) return null
  const event = recOf(envelope.event)
  if (event.type === 'subagent_event') return agentLiveEventOf(recOf(event.payload), agentId, depth + 1)
  const type = textOf(event.type)
  return !agentId || textOf(envelope.agent_id) !== agentId || !LIVE_TYPES.has(type) ? null : { type, payload: recOf(event.payload) }
}

export const appendLiveEvent = <T extends AgentLiveEvent>(events: readonly T[], event: T): readonly T[] => [...events, event].slice(-MAX_LIVE_EVENTS)

export function retainLiveEvents<T extends AgentLiveEvent & { readonly seq: number }>(events: readonly T[], sent: number, page: HistoryPage): readonly T[] {
  const answered = new Set<string>()
  for (const a of page.actions) for (const m of a.messages) {
    const r = recOf(m)
    if (r.role === 'tool' && typeof r.tool_call_id === 'string') answered.add(r.tool_call_id)
  }
  return events.filter(e => {
    if (e.seq > sent) return true
    if (e.type !== 'tool_call' && e.type !== 'tool_result') return false
    const id = textOf(e.payload.tool_call_id) || textOf(e.payload.id)
    return Boolean(id) && !answered.has(id)
  })
}

const liveResultPayload = (id: string, p: Readonly<Record<string, unknown>>): Record<string, unknown> => ({
  tool_call_id: id,
  name: textOf(p.name),
  return_value: typeof p.result_full === 'string' ? p.result_full : textOf(p.return_value),
  ...(typeof p.duration_ms === 'number' ? { duration_ms: p.duration_ms } : {}),
  ...(p.permitted === false ? { permitted: false } : {}),
  ...(textOf(p.error) ? { error: textOf(p.error) } : {}),
})

export function settleSavedTools(saved: readonly Block[], events: readonly AgentLiveEvent[]): Block[] {
  const results = new Map<string, Readonly<Record<string, unknown>>>()
  for (const { type, payload } of events) {
    const id = type === 'tool_result' ? (textOf(payload.tool_call_id) || textOf(payload.id)) : ''
    if (id) results.set(id, payload)
  }
  if (!results.size) return [...saved]
  return saved.map(block => {
    if (block.kind !== 'tools' || !block.items.some(i => i.state === 'working' && results.has(i.id))) return block
    const items = block.items.map((item): ToolItem => {
      const p = item.state === 'working' ? results.get(item.id) : undefined
      if (!p) return item
      const b = new BlockBuilder()
      b.push('tool_call', { id: item.id, name: item.name, arguments: item.input })
      b.push('tool_result', liveResultPayload(item.id, p))
      const settled = b.snapshot(true).flatMap(n => (n.kind === 'tools' ? n.items : [])).find(n => n.id === item.id)
      if (!settled) return item
      const { error: _e, ...rest } = item
      return { ...rest, state: settled.state, output: settled.output, dur: settled.dur, ...(settled.error ? { error: settled.error } : {}) }
    })
    return { ...block, items, running: items.some(i => i.state === 'working') }
  })
}

export const toolIdsOf = (blocks: readonly Block[]): ReadonlySet<string> =>
  new Set(blocks.flatMap(b => (b.kind === 'tools' ? b.items.map(i => i.id) : [])))

export function liveAgentBlocks(events: readonly AgentLiveEvent[], saved: ReadonlySet<string>, active: boolean): Block[] {
  const b = new BlockBuilder()
  for (const { type, payload } of events) {
    if (type === 'text_part') { const v = textOf(payload.text_full) || textOf(payload.text); if (v) b.push('text_part', { text: v }) }
    else if (type === 'think_part') { const v = textOf(payload.think) || textOf(payload.text); if (v) b.push('think_part', { think: v }) }
    else if (type === 'tool_call') {
      const id = textOf(payload.id) || textOf(payload.tool_call_id)
      if (id && !saved.has(id)) b.push('tool_call', { id, name: textOf(payload.name), arguments: textOf(payload.arguments_full) || textOf(payload.arguments) })
    } else if (type === 'tool_result') {
      const id = textOf(payload.tool_call_id) || textOf(payload.id)
      if (id && !saved.has(id)) b.push('tool_result', liveResultPayload(id, payload))
    } else if (type === 'turn_end') b.finalize()
  }
  return [...(active ? b.snapshot(true) : b.all())]
}

export function agentTranscriptBlocks(saved: readonly Block[], live: readonly Block[], active: boolean): Block[] {
  const blocks = [...saved, ...live]
  const last = blocks.at(-1)
  if (active && !live.length && last && (last.kind === 'agent' || last.kind === 'thinking') && !last.streaming) {
    blocks[blocks.length - 1] = { ...last, streaming: true }
  }
  return blocks
}
