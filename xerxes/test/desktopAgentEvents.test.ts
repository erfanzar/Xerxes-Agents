// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { foldAgentEvent } from '../src/desktop/renderer/agentEvents.js'
import type { SessionRow } from '../src/desktop/renderer/types.js'

const ev = (type: string, payload: Record<string, unknown> = {}, id = 'child') => ({ agent_id: id, title: `Agent ${id}`, model: 'test-model', goal: 'Check cancellation', event: { type, payload } })
const fold = (steps: Array<[Record<string, unknown>, number?]>) => steps.reduce<readonly SessionRow[]>((rows, [e, t]) => foldAgentEvent(rows, e, t), [])

test('child calls pair by id across concurrent results and preserve denied output', () => {
  const rows = fold([
    [ev('turn_begin'), 100], [ev('tool_call', { id: 'one', name: 'read_file', arguments: 'src/a.ts' }), 110],
    [ev('tool_call', { id: 'two', name: 'exec_command', arguments: 'bun test' }), 120],
    [ev('tool_result', { tool_call_id: 'two', name: 'exec_command', permitted: false, return_value: 'Permission denied', duration_ms: 250 }), 370],
    [ev('tool_result', { tool_call_id: 'one', name: 'read_file', return_value: 'export const a = 1', duration_ms: 500 }), 610],
  ])
  expect(rows[0]?.agentDetails?.toolCalls?.map(c => [c.id, c.state])).toEqual([['one', 'done'], ['two', 'failed']])
  expect(rows[0]?.agentDetails?.toolCalls?.[1]?.error).toBe('Permission denied')
  expect(rows[0]?.agentDetails?.toolCalls?.[0]?.output).toBe('export const a = 1')
})

test('nested events retain child identity and terminal state survives late progress', () => {
  let rows = fold([[ev('turn_begin')], [{ ...ev('subagent_event'), event: { type: 'subagent_event', payload: ev('turn_begin', {}, 'grandchild') } }]])
  expect(rows.map(r => r.id)).toEqual(['child', 'grandchild'])
  rows = foldAgentEvent(foldAgentEvent(rows, ev('turn_end', { status: 'cancelled', summary: 'Stopped by user' })), ev('think_part', { think: 'Late frame' }))
  expect(rows[0]?.status).toBe('cancelled'); expect(rows[0]?.agentDetails?.summary).toBe('Stopped by user'); expect(rows[1]?.status).toBe('running')
})

test('completion without a result does not paint pending tools as successful', () => {
  const rows = fold([[ev('tool_call', { id: 'pending', name: 'exec_command' })], [ev('turn_end', { status: 'interrupted' })]])
  expect(rows[0]?.agentDetails?.toolCalls?.[0]?.state).toBe('failed')
  expect(rows[0]?.agentDetails?.toolCalls?.[0]?.error).toContain('before a tool result')
})

test('malformed frames are ignored and progress is bounded', () => {
  expect(foldAgentEvent([], { event: null })).toEqual([])
  let rows: readonly SessionRow[] = []
  for (let i = 0; i < 120; i++) rows = foldAgentEvent(rows, ev('text_part', { text: `line ${i}` }))
  expect(rows[0]?.agentDetails?.notes).toHaveLength(40)
})

test('a resumed agent becomes working again and clears the previous failure', () => {
  const rows = fold([[ev('turn_end', { status: 'failed', error: 'Old error', summary: 'Old failed attempt' }), 100], [ev('turn_begin'), 200]])
  expect(rows[0]?.status).toBe('running'); expect(rows[0]?.agentDetails?.error).toBe('')
  expect(rows[0]?.agentDetails?.summary).toBe(''); expect(rows[0]?.agentDetails?.startedAt).toBe(200)
})

test('base agent and explicit provider settings survive partial progress and cancellation', () => {
  const rows = fold([[{ ...ev('turn_begin'), subagent_type: 'reviewer', provider_profile: 'work', reasoning_effort: 'high', parent_id: 'parent' }], [ev('text_part', { text: 'Checking changes' })], [ev('turn_end', { status: 'cancelled' })]])
  expect(rows[0]?.agentDetails).toMatchObject({ baseAgent: 'reviewer', providerProfile: 'work', reasoningEffort: 'high', parentId: 'parent' })
  expect(rows[0]?.status).toBe('cancelled')
})
