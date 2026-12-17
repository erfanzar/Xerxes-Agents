// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { READ_STATE_RESET_NOTE, withReadStateResetNote } from '../src/cli/daemon.js'
import { COMPACTION_SUMMARY_MARKER } from '../src/context/compressor.js'
import { formatSubagentResults, messageToChatMessage } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { SpawnedAgentManagerPort, SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import { clipPlanResult, planStepMessage, registerClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import type { ChatMessage } from '../src/types/messages.js'

const snap = (id: string, status: SpawnedAgentSnapshot['status'], extra: Partial<SpawnedAgentSnapshot> = {}): SpawnedAgentSnapshot => ({
  agentId: 'coder', closed: false, createdAt: '2026-12-17T00:00:00.000Z', id, name: id, promptProfile: 'coder', queueSize: 0,
  status, title: id, updatedAt: '2026-12-17T00:00:00.000Z', ...extra,
})

function harness(finish: (id: string, message: string) => SpawnedAgentSnapshot) {
  const spawned: { id: string; message: string }[] = []
  const manager: SpawnedAgentManagerPort = {
    close: id => ({ ...snap(id, 'closed'), previousStatus: 'running' }), listHandles: () => [], resume: id => snap(id, 'running'),
    sendInput: async id => snap(id ?? '', 'running'),
    spawn: async options => { const id = options?.nickname ?? 'x'; spawned.push({ id, message: options?.message ?? '' }); return snap(id, 'running') },
    wait: async targets => {
      const all = targets.map(t => finish(t, spawned.find(s => s.id === t)?.message ?? ''))
      return { completed: all.filter(s => s.status !== 'running'), pending: all.filter(s => s.status === 'running') }
    },
  }
  const reg = new ToolRegistry()
  registerClaudeWorkflowTools(reg, {
    subagentManager: manager,
    planGenerator: { generate: async () => [{ id: 'one', agent: 'coder', description: 'Do part one', depends: [] }, { id: 'two', agent: 'coder', description: 'Do part two', depends: ['one'] }] },
  })
  const run = async (args: Record<string, unknown>) => JSON.parse(await reg.execute({ id: 'p', type: 'function', function: { name: 'PlanTool', arguments: { objective: 'Ship the feature', ...args } } }, { metadata: {} })) as Record<string, unknown>
  return { run, spawned }
}

test('PlanTool only plans by default; execute=true runs the steps', async () => {
  const h = harness(id => snap(id, 'completed', { lastOutput: `done ${id}` }))
  const planned = await h.run({})
  expect(planned.executed).toBe(false)
  expect(h.spawned).toHaveLength(0)
  const ran = await h.run({ execute: true })
  expect(ran).toMatchObject({ executed: true, status: 'complete' })
  expect(h.spawned).toHaveLength(2)
})

test('every step prompt starts with the overall objective and prior results carry an explicit truncation marker', async () => {
  const big = 'r'.repeat(10_000)
  const h = harness(id => snap(id, 'completed', { lastOutput: id.startsWith('plan-one') ? big : 'ok' }))
  await h.run({ execute: true })
  for (const s of h.spawned) expect(s.message.startsWith('## Overall objective\nShip the feature\n\n## Task (Step ')).toBe(true)
  const second = h.spawned.find(s => s.id.startsWith('plan-two'))!
  expect(second.message).toMatch(/\[truncated 4000 chars; full result via TaskOutputTool plan-one-[0-9a-f]+\]/)
  expect(second.message.length).toBeGreaterThan(6_000)
  expect(planStepMessage('O', { id: '1', description: 'D' }, '')).toBe('## Overall objective\nO\n\n## Task (Step 1 of plan)\n\nD')
  expect(clipPlanResult('abc', 10, 't')).toBe('abc')
})

test('steps still running after the wait return status incomplete with pending and not-started steps, never a finished-looking plan', async () => {
  const h = harness(id => snap(id, 'running'))
  const out = await h.run({ execute: true })
  expect(out.status).toBe('incomplete')
  expect((out.pending_steps as { step: string; task_id: string }[]).map(p => p.step)).toEqual(['one'])
  expect(out.not_started_steps).toEqual(['two'])
  expect(String(out.note)).toContain('NOT complete')
  expect(String(out.note)).toContain('TaskOutputTool')
})

test('joined subagent results keep a hard 16k total with a per-agent floor; truncations and held-back agents name TaskOutputTool', () => {
  const few = formatSubagentResults(Array.from({ length: 8 }, (_, i) => snap(`agent-${i}`, 'completed', { lastOutput: 'e'.repeat(20_000) })))
  expect(few.join('\n').length).toBeLessThanOrEqual(16_000)
  for (const [i, block] of few.entries()) {
    expect(block.length).toBeGreaterThan(1_500)
    expect(block).toContain(`full output via TaskOutputTool agent-${i}`)
  }
  const many = formatSubagentResults(Array.from({ length: 30 }, (_, i) => snap(`agent-${i}`, 'completed', { lastOutput: 'e'.repeat(20_000) })))
  expect(many.join('\n').length).toBeLessThanOrEqual(16_000)
  expect(many).toHaveLength(30)
  const bodies = many.filter(b => b.startsWith('[agent result '))
  const held = many.filter(b => b.includes('result held back to fit the context budget'))
  expect(bodies.length).toBeGreaterThan(0)
  expect(held.length).toBeGreaterThan(0)
  expect(bodies.length + held.length).toBe(30)
  for (const b of bodies) expect(b.length).toBeGreaterThan(1_500)
  expect(held.at(-1)).toBe('[agent-29: result held back to fit the context budget; read it with TaskOutputTool task_id=agent-29]')
})

test('daemon resume keeps per-block thinking (thinking_blocks) on assistant messages', () => {
  const blocks = [{ thinking: 'a', signature: 'sig-1' }, { redacted: 'opaque' }, { thinking: 'b', signature: 'sig-2' }]
  const [resumed] = messageToChatMessage({ role: 'assistant', content: 'done', thinking: 'ab', thinking_signature: 'sig-2', thinking_blocks: blocks } as never)
  expect(resumed).toMatchObject({ role: 'assistant', thinking: 'ab', thinking_signature: 'sig-2', thinking_blocks: blocks })
  const [legacy] = messageToChatMessage({ role: 'assistant', content: 'done', thinking: 'ab', thinking_signature: 'sig-2' } as never)
  expect(legacy && 'thinking_blocks' in legacy).toBe(false)
  const [malformed] = messageToChatMessage({ role: 'assistant', content: 'x', thinking_blocks: [{ bogus: 1 }] } as never)
  expect(malformed && 'thinking_blocks' in malformed).toBe(false)
})

test('mid-turn compaction tells the model that file read state was reset', () => {
  const messages = [
    { role: 'user', content: 'summary', [COMPACTION_SUMMARY_MARKER]: true },
    { role: 'user', content: 'latest request' },
  ] as unknown as ChatMessage[]
  const noted = withReadStateResetNote(messages)
  expect(noted[0]!.content).toBe(`summary\n\n${READ_STATE_RESET_NOTE}`)
  expect(noted[1]).toBe(messages[1]!)
  expect(withReadStateResetNote(noted)[0]!.content).toBe(noted[0]!.content)
})
