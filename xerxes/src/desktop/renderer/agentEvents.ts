// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject, nonNegNum, str } from '../../client/wireSchema.js'
import type { AgentGroupInfo, SessionRow, ToolItem } from './types.js'

const text = (v: unknown): string => str(v) ?? ''
const rec = (v: unknown): Record<string, unknown> => (isPlainObject(v) ? v : {})
const strings = (v: unknown, fb: readonly string[]): readonly string[] => (Array.isArray(v) ? v.filter((i): i is string => typeof i === 'string') : fb)
const append = (vals: readonly string[] = [], v: string): readonly string[] => (v ? [...vals, v].slice(-40) : vals)
const EVENT_TYPES = new Set(['turn_begin', 'turn_end', 'think_part', 'text_part', 'tool_call', 'tool_result'])

export function agentGroupOf(value: unknown): AgentGroupInfo | undefined {
  const g = rec(value), id = text(g.id).trim()
  if (!id) return undefined
  const label = text(g.label).trim(), phase = text(g.phase).trim()
  return { id, ...(label ? { label } : {}), ...(phase ? { phase } : {}) }
}

export function foldAgentEvent(rows: readonly SessionRow[], envelope: Record<string, unknown>, now = Date.now(), depth = 0): readonly SessionRow[] {
  if (depth > 32) return rows
  const event = rec(envelope.event), payload = rec(event.payload)
  if (event.type === 'subagent_event') return foldAgentEvent(rows, payload, now, depth + 1)
  const kind = text(event.type), id = text(envelope.agent_id)
  if (!id || !EVENT_TYPES.has(kind)) return rows
  const existing = rows.find(r => r.id === id), old = existing?.agentDetails
  const status = kind === 'turn_begin' ? (text(payload.status) || 'running')
    : kind === 'turn_end' ? (text(payload.status) || (payload.cancelled === true ? 'interrupted' : payload.error ? 'failed' : 'completed'))
    : (existing?.status || 'running')
  let calls = kind === 'turn_begin' ? [] : old?.toolCalls ?? []
  if (kind === 'tool_call') {
    const callId = text(payload.tool_call_id) || text(payload.id) || `${id}:${calls.length}`
    if (!calls.some(c => c.id === callId)) {
      const name = text(payload.name) || 'tool', args = text(payload.arguments)
      calls = [...calls, { id: callId, name, verb: name, arg: args, input: args, output: '', dur: '', state: 'working' } satisfies ToolItem].slice(-100)
    }
  } else if (kind === 'tool_result') {
    const callId = text(payload.tool_call_id) || text(payload.id)
    const match = callId ? calls.findIndex(c => c.id === callId) : calls.findLastIndex(c => c.state === 'working' && c.name === text(payload.name))
    const failed = payload.permitted === false || payload.ok === false || Boolean(payload.error)
    const result = text(payload.return_value) || text(payload.output), dur = nonNegNum(payload.duration_ms)
    const name = text(payload.name) || 'tool'
    const base = match >= 0 ? calls[match]! : { id: callId || `${id}:result:${calls.length}`, name, verb: name, input: '', arg: '', output: '', dur: '', state: 'working' as const }
    const item: ToolItem = { ...base, state: failed ? 'failed' : 'done', output: result, dur: dur === undefined ? '' : `${(dur / 1000).toFixed(1)}s`, ...(failed ? { error: text(payload.error) || result || 'Tool denied or failed' } : {}) }
    calls = match >= 0 ? calls.map((c, i) => (i === match ? item : c)) : [...calls, item].slice(-100)
  } else if (kind === 'turn_end') {
    calls = calls.map(c => (c.state === 'working' ? { ...c, state: 'failed', error: 'Agent ended before a tool result was received' } : c))
  }
  const durationSeconds = nonNegNum(payload.duration_seconds) ?? old?.durationSeconds
  const group = agentGroupOf(envelope.group) ?? old?.group
  const next: SessionRow = {
    ...(existing ?? { id, key: id, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false }),
    title: text(envelope.title) || text(envelope.agent_name) || existing?.title || id,
    status,
    agentDetails: {
      ...old,
      ...(group ? { group } : {}),
      summary: text(envelope.summary) || text(payload.summary) || (kind === 'turn_begin' ? '' : old?.summary) || '',
      error: text(payload.error) || (kind === 'turn_begin' ? '' : old?.error) || '',
      model: text(envelope.model) || old?.model || '',
      baseAgent: text(envelope.subagent_type) || text(envelope.agent_name) || old?.baseAgent || '',
      providerProfile: text(envelope.provider_profile) || old?.providerProfile || '',
      reasoningEffort: text(envelope.reasoning_effort) || old?.reasoningEffort || '',
      goal: text(envelope.goal) || old?.goal || '',
      parentId: text(envelope.parent_id) || old?.parentId || '',
      toolCount: nonNegNum(envelope.tool_count) ?? old?.toolCount,
      inputTokens: nonNegNum(envelope.input_tokens) ?? old?.inputTokens,
      outputTokens: nonNegNum(envelope.output_tokens) ?? old?.outputTokens,
      filesRead: strings(envelope.files_read, old?.filesRead ?? []),
      filesWritten: strings(envelope.files_written, old?.filesWritten ?? []),
      thinking: kind === 'turn_begin' ? [] : kind === 'think_part' ? append(old?.thinking, text(payload.think)) : old?.thinking ?? [],
      notes: kind === 'turn_begin' ? [] : kind === 'text_part' ? append(old?.notes, text(payload.text)) : old?.notes ?? [],
      toolCalls: calls,
      startedAt: kind === 'turn_begin' ? now : old?.startedAt ?? now,
      lastEventAt: now,
      ...(durationSeconds === undefined ? {} : { durationSeconds }),
    },
  }
  return existing ? rows.map(r => (r.id === id ? next : r)) : [...rows, next]
}
