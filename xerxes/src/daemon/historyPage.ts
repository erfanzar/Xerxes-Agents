// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { ValidationError } from '../core/errors.js'
import { readTurnOutcome } from '../types/turnOutcome.js'
import { sentToCloud } from '../client/sentToCloud.js'
import { madeFilesByTurn } from './madeFiles.js'
import type { DaemonSession } from './runtime.js'

type RawMessage = DaemonSession['messages'][number]
export interface HistoryAction { id: string; messages: RawMessage[]; executions: unknown[]; thinking: unknown[] }

const rec = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : {})
const visibleContent = (c: unknown) => Array.isArray(c) ? c.filter(p => !['tool_use', 'tool_result'].includes(String(rec(p).type))) : c
const hasVisible = (c: unknown): boolean => typeof c === 'string' ? c.trim().length > 0 : Array.isArray(c) && c.length > 0
const actionHash = (action: HistoryAction | undefined): string => createHash('sha256').update(JSON.stringify(action)).digest('hex')
const callRecords = (m: RawMessage): Record<string, unknown>[] => [
  ...(Array.isArray(m.tool_calls) ? m.tool_calls.map(rec) : []),
  ...(Array.isArray(m.content) ? m.content.filter(p => rec(p).type === 'tool_use').map(p => { const o = rec(p); return { id: o.id, function: { name: o.name, arguments: o.input ?? o.arguments } } }) : []),
]

type HistorySource = Pick<DaemonSession, 'messages' | 'toolExecutions' | 'thinkingContent'> & Partial<Pick<DaemonSession, 'metadata'>>

export function sessionHistoryActions(session: HistorySource): HistoryAction[] {
  const results = new Map<string, unknown>(), executions = new Map<string, unknown>(), calls = new Set<string>()
  for (const raw of session.toolExecutions) { const e = rec(raw), id = e.toolCallId ?? e.tool_call_id; if (typeof id === 'string') executions.set(id, raw) }
  for (const m of session.messages) {
    if (m.role === 'tool' && typeof m.tool_call_id === 'string') results.set(m.tool_call_id, m.content)
    if (Array.isArray(m.content)) for (const p of m.content) { const o = rec(p); if (o.type === 'tool_result' && typeof o.tool_use_id === 'string') results.set(o.tool_use_id, o.content) }
    for (const c of callRecords(m)) if (typeof c.id === 'string') calls.add(c.id)
  }
  const actions: HistoryAction[] = [], renderedCalls = new Set<string>()
  const made = madeFilesByTurn(session.metadata)
  let assistant = 0, turnStart = 0
  const pushTool = (id: string, call: Record<string, unknown>, actionId: string): void => {
    if (renderedCalls.has(id)) return
    renderedCalls.add(id)
    const ex = rec(executions.get(id)), fn = rec(call.function), result = results.get(id) ?? ex.result
    actions.push({
      id: actionId, executions: executions.has(id) ? [ex] : [], thinking: [],
      messages: [
        { role: 'assistant', content: '', tool_calls: [{ id, type: 'function', function: { name: String(fn.name ?? ex.name ?? 'Tool'), arguments: fn.arguments ?? ex.inputs ?? {} } }] },
        ...(result !== undefined ? [{ role: 'tool', tool_call_id: id, content: result } as RawMessage] : []),
      ],
    })
  }
  const hasLaterAssistantText = (from: number): boolean => {
    for (let j = from + 1; j < session.messages.length; j += 1) {
      const next = session.messages[j]!
      if (next.role === 'user') return false
      if (next.role === 'assistant' && hasVisible(visibleContent(next.content))) return true
    }
    return false
  }
  session.messages.forEach((m, index) => {
    try {
      if (m.role === 'system') return
      if (m.role === 'user' && m.origin !== 'harness') turnStart = index
      if (m.role === 'tool') { const id = String(m.tool_call_id ?? `legacy-${index}`); if (!calls.has(id)) pushTool(id, {}, `${index}:tool`); return }
      const content = visibleContent(m.content), hasContent = hasVisible(content), msgCalls = callRecords(m)
      const thinking = m.role === 'assistant' ? m.thinking ?? session.thinkingContent[assistant] : undefined
      if (m.role === 'assistant') assistant += 1
      const pushCalls = () => msgCalls.forEach((c, off) => { if (typeof c.id === 'string') pushTool(c.id, c, `${index}:tool:${off}`) })
      if (m.role === 'assistant' && hasContent && msgCalls.length > 0 && !hasLaterAssistantText(index)) {
        if (thinking) actions.push({ id: `${index}:thinking`, messages: [{ role: 'assistant', content: '', thinking }], executions: [], thinking: [thinking] })
        pushCalls()
        actions.push({ id: `${index}:message`, messages: [{ ...m, content, thinking: undefined, tool_calls: undefined, turn_outcome: undefined }], executions: [], thinking: [] })
      } else {
        if (hasContent || thinking) actions.push({ id: `${index}:message`, messages: [{ ...m, content, tool_calls: undefined, turn_outcome: undefined }], executions: [], thinking: thinking ? [thinking] : [] })
        pushCalls()
      }
    } finally {
      const outcome = readTurnOutcome(m.turn_outcome)
      if (outcome) actions.push({ id: `${index}:outcome`, messages: [{ role: 'assistant', content: '', turn_outcome: outcome }], executions: [], thinking: [] })
      const files = outcome?.turn_id ? made.get(outcome.turn_id) : undefined
      if (files) actions.push({ id: `${index}:files`, messages: [{ role: 'assistant', content: '', made_files: files }], executions: [], thinking: [] })
      const sent = outcome ? sentToCloud(session.messages.slice(turnStart + 1, index + 1)) : []
      if (sent.length) actions.push({ id: `${index}:sent`, messages: [{ role: 'assistant', content: '', sent_to_cloud: sent }], executions: [], thinking: [] })
    }
  })
  return actions
}

export function historyLimit(value: unknown): number | undefined {
  if (value === undefined) return undefined
  if (!Number.isInteger(value) || (value as number) < 0 || (value as number) > 100) throw new ValidationError('history_limit', 'must be an integer from 0 to 100', value)
  return value as number
}

export const encodeHistoryCursor = (sessionId: string, index: number, action: HistoryAction): string =>
  Buffer.from(JSON.stringify({ session: sessionId, index, anchor: actionHash(action) })).toString('base64url')

export function sessionHistoryPage(session: Pick<DaemonSession, 'id'> & HistorySource, limit: number, before?: unknown) {
  const actions = sessionHistoryActions(session)
  let end = actions.length
  if (before !== undefined && before !== null) {
    if (typeof before !== 'string' || before.length > 1024) throw new ValidationError('before', 'invalid history cursor', before)
    let cursor: Record<string, unknown>
    try { cursor = rec(JSON.parse(Buffer.from(before, 'base64url').toString())) } catch { throw new ValidationError('before', 'invalid history cursor', before) }
    if (cursor.session !== session.id || !Number.isInteger(cursor.index) || (cursor.index as number) < 0 || (cursor.index as number) >= actions.length || cursor.anchor !== actionHash(actions[cursor.index as number])) {
      throw new ValidationError('before', 'History changed. Reopen this session to load its current history.', before)
    }
    end = cursor.index as number
  }
  const start = Math.max(0, end - limit)
  return { actions: actions.slice(start, end), start, has_more: start > 0, before: start > 0 ? encodeHistoryCursor(session.id, start, actions[start]!) : null, total_actions: actions.length }
}
