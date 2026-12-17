// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { repairToolMessageSequence } from '../src/context/toolPairRepair.js'
import type { CompletionRequest, LlmDelta } from '../src/llms/client.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { OUTPUT_LIMIT_RETRY_MAX_TOKENS, runTurn, type SteerInput } from '../src/streaming/loop.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } })
const call = (name: string, id: string, args: JsonObject = {}): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })

async function collect(stream: AsyncGenerator<StreamEvent>): Promise<StreamEvent[]> {
  const out: StreamEvent[] = []
  for await (const event of stream) out.push(event)
  return out
}

describe('empty final reply', () => {
  test('a fully empty first reply ends as turn_failed, not completed', async () => {
    const state = createAgentState()
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('ReadFile')], userMessage: 'hi' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> { yield { content: '' } } },
    }))
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'turn_failed' })
  })

  test('an empty reply after tool work that survives every nudge ends as turn_failed', async () => {
    let calls = 0
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [def('ReadFile')], userMessage: 'review' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        calls += 1
        if (calls === 1) { yield { toolCalls: [call('ReadFile', 'r1', { path: 'a' })] }; return }
        yield { content: ' ' }
      } },
      toolExecutor: { async execute() { return 'body' } },
    }))
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'turn_failed' })
  })

  test('a thinking-only reply is nudged first and still ends as turn_failed when it stays empty', async () => {
    const requests: CompletionRequest[] = []
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), userMessage: 'hi' }, {
      llm: { async *stream(req): AsyncGenerator<LlmDelta> { requests.push(req); yield { thinking: 'pondering' } } },
    }))
    expect(requests.length).toBeGreaterThan(1)
    expect(JSON.stringify(requests[1]?.messages)).toContain('no tool call the harness could')
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'turn_failed' })
  })

  test('a visible final answer still ends as completed', async () => {
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), userMessage: 'hi' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> { yield { content: 'Hello.' } } },
    }))
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })
})

describe('de-duplicator does not rewrite saved history', () => {
  test('earlier messages keep their exact content and identity across a replayed round', async () => {
    const state = createAgentState()
    let calls = 0
    const snapshots: unknown[][] = []
    await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('ReadFile')], userMessage: 'go' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        calls += 1
        snapshots.push(state.messages.map(m => m))
        if (calls === 1) { yield { content: 'Sentinel: amber-ibis-73', toolCalls: [call('ReadFile', 'r1', { path: 'a' })] }; return }
        yield { content: 'Sentinel: amber-ibis-73 and the final answer.' }
      } },
      toolExecutor: { async execute() { return 'body' } },
    }))
    const before = snapshots[1]!
    // Every message that existed before the replayed round is the same object with the same content afterwards.
    before.forEach((m, i) => { expect(state.messages[i]).toBe(m as never) })
    expect(state.messages.find(m => m.role === 'assistant')?.content).toBe('Sentinel: amber-ibis-73')
  })
})

describe('tool pair repair keeps real results', () => {
  type M = Record<string, unknown>
  const asst = (ids: string[]): M => ({ role: 'assistant', content: '', tool_calls: ids.map(id => ({ id, type: 'function', function: { name: 'ReadFile', arguments: {} } })) })
  const tool = (id: string, content = `r-${id}`): M => ({ role: 'tool', tool_call_id: id, name: 'ReadFile', content })

  test('a system message between a call and its results does not replace the real results', () => {
    const out = repairToolMessageSequence<M>([{ role: 'user', content: 'go' }, asst(['a', 'b']), { role: 'system', content: 'note' }, tool('a'), tool('b'), { role: 'user', content: 'next' }])
    expect(out.filter(m => m.role === 'tool').map(m => m.content)).toEqual(['r-a', 'r-b'])
    expect(out.map(m => m.role)).toEqual(['user', 'assistant', 'tool', 'tool', 'system', 'user'])
    expect(JSON.stringify(out)).not.toContain('unavailable after context compaction')
  })

  test('only true orphans and duplicates are dropped; a call with no result anywhere gets the placeholder', () => {
    const out = repairToolMessageSequence<M>([tool('orphan'), asst(['a', 'b']), tool('a'), tool('a', 'dup'), { role: 'user', content: 'x' }, asst([]), tool('b', 'late')])
    const tools = out.filter(m => m.role === 'tool')
    expect(tools.map(m => [m.tool_call_id, m.content])).toEqual([['a', 'r-a'], ['b', '[Tool result unavailable after context compaction]']])
  })

  test('an already-valid sequence is unchanged', () => {
    const seq: M[] = [{ role: 'user', content: 'go' }, asst(['a']), tool('a'), { role: 'assistant', content: 'done' }]
    expect(repairToolMessageSequence(seq)).toEqual(seq)
  })
})

describe('loop guards ignore harness-injected messages', () => {
  const failing = async (deps: { drainAgentEvents?: () => readonly string[]; drainSteer?: () => readonly SteerInput[] }, maxToolTurns = 8) => {
    const requests: CompletionRequest[] = []
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [def('exec_command')], userMessage: 'run it', maxToolTurns }, {
      ...deps,
      llm: { async *stream(req): AsyncGenerator<LlmDelta> { requests.push(req); yield { toolCalls: [call('exec_command', `x${requests.length}`, { cmd: 'false' })] } } },
      toolExecutor: { async execute() { throw new Error('boom') } },
    }))
    return { requests, events }
  }

  test('identical failing calls still trip the guard while subagent events keep arriving', async () => {
    let n = 0
    const { requests, events } = await failing({ drainAgentEvents: () => [`[agent result title="child ${++n}" status=running]`] })
    expect(requests).toHaveLength(4)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })

  test('an agent-authored steer does not reset the guard', async () => {
    const actor = { principal_kind: 'agent' as const, principal_id: 'a1', display_name: 'worker', action_id: 'x', action_kind: 'steer' as const, recorded_at: '2026-12-17T00:00:00Z' }
    const { requests } = await failing({ drainSteer: () => [{ text: 'board wake', images: [], author: { display_name: 'worker', actor } }] })
    expect(requests).toHaveLength(4)
  })

  test('a human steer each round still resets it', async () => {
    const { requests, events } = await failing({ drainSteer: () => ['try something else'] }, 6)
    expect(requests).toHaveLength(6)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })
})

describe('output-limit override', () => {
  test('the 64k raise after a cut tool call is dropped once a round finishes normally', async () => {
    const requests: CompletionRequest[] = []
    await collect(runTurn({ model: 'claude-fixture', permissionMode: 'accept-all', state: createAgentState(), tools: [def('WriteFile'), def('ReadFile')], userMessage: 'write' }, {
      llm: { async *stream(req): AsyncGenerator<LlmDelta> {
        requests.push(req)
        if (requests.length === 1) { yield { toolCalls: [call('WriteFile', 'w1', { path: 'a', content: 'half' })], finishReason: 'length' }; return }
        if (requests.length === 2) { yield { toolCalls: [call('ReadFile', 'r1', { path: 'a' })], finishReason: 'tool_calls' }; return }
        yield { content: 'done' }
      } },
      toolExecutor: { async execute() { return 'ok' } },
    }))
    expect(requests).toHaveLength(3)
    expect(requests[1]?.maxTokens).toBe(OUTPUT_LIMIT_RETRY_MAX_TOKENS)
    expect(requests[2]?.maxTokens).toBeUndefined()
  })
})
