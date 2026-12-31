// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { ToolExecutor } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { PolicyEngine, ToolPolicy } from '../src/security/policy.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const toolCall = (name: string, args: JsonObject = {}, id = 'call-1'): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })
const READ_FILE: ToolDefinition = { type: 'function', function: { name: 'ReadFile', description: 'Read a file.', parameters: { type: 'object', properties: { path: { type: 'string' } } } } }
const readCall = (id: string, path = 'README.md') => toolCall('ReadFile', { path }, id)
const okExec: ToolExecutor = { async execute() { return 'tool result' } }
const collect = async (events: AsyncIterable<StreamEvent>): Promise<StreamEvent[]> => {
  const out: StreamEvent[] = []
  for await (const e of events) out.push(e)
  return out
}
const toolThenText = () => {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = {
    async *stream(req) {
      requests.push(req)
      if (requests.length === 1) { yield { toolCalls: [readCall('call-read')], usage: { inputTokens: 5, outputTokens: 6, cacheReadTokens: 3, cacheCreationTokens: 2 } }; return }
      yield { content: 'done', usage: { inputTokens: 7, outputTokens: 8 } }
    },
  }
  return { llm, requests }
}

test('streaming loop inserts drained steering before the following provider request', async () => {
  const { llm, requests } = toolThenText()
  const batches = [[], ['please reconsider the approach'], []] as string[][]
  const drained: string[][] = []
  await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'inspect the project' }, {
    drainSteer: () => { const b = batches.shift() ?? []; drained.push(b); return b },
    llm, toolExecutor: okExec,
  }))
  expect(drained).toEqual([[], ['please reconsider the approach'], []])
  expect(requests).toHaveLength(2)
  expect(requests[0]?.messages.some(m => String(m.content).includes('please reconsider'))).toBe(false)
  expect(requests[1]?.messages).toContainEqual({ role: 'user', content: '[steer from user]\nplease reconsider the approach' })
})

test('streaming loop sends a steer that carries an image as text plus image parts', async () => {
  const { llm, requests } = toolThenText()
  const part = { type: 'image_url' as const, image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } }
  const batches = [[], [{ text: 'this screenshot shows the bug', images: [part] }], []]
  await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'inspect the project' }, {
    drainSteer: () => batches.shift() ?? [], llm, toolExecutor: okExec,
  }))
  expect(requests[1]?.messages).toContainEqual({ role: 'user', content: [{ type: 'text', text: '[steer from user]\nthis screenshot shows the bug' }, part] })
})

test('streaming loop saves a steer that arrives with a terminal text response for the next turn', async () => {
  const state = createAgentState()
  const batches = [[], ['make a follow-up todo']] as string[][]
  const events = await collect(runTurn({ model: 'gpt-4o', state, userMessage: 'finish the task' }, {
    drainSteer: () => batches.shift() ?? [], llm: { async *stream() { yield { content: 'finished' } } },
  }))
  expect(events).toContainEqual({ type: 'text', text: '\n[Steer saved for next turn: make a follow-up todo]' })
  expect(state.messages).toContainEqual({ role: 'user', content: '[steer from user saved for next turn]\nmake a follow-up todo' })
})

test('streaming loop injects passive sub-agent events through the explicit native dependency', async () => {
  const { llm, requests } = toolThenText()
  const batches = [[], ['[agent researcher] completed source scan']] as string[][]
  await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'research the project' }, {
    drainAgentEvents: () => batches.shift() ?? [], llm, toolExecutor: okExec,
  }))
  expect(requests[1]?.messages).toContainEqual({ role: 'user', origin: 'harness', content: '[sub-agent events]\n[agent researcher] completed source scan' })
})

test('streaming loop waits for detached subagents and resumes the same parent turn with their results', async () => {
  const requests: CompletionRequest[] = []
  let waits = 0
  const state = createAgentState()
  const events = await collect(runTurn({ model: 'gpt-4o', state, userMessage: 'run the parallel review' }, {
    awaitAgentEvents: async () => waits++ === 0 ? ['[agent result title="Review" status=completed]\nreview findings\n[/agent result]'] : [],
    llm: { async *stream(req) { requests.push(req); yield { content: requests.length === 1 ? 'The review is running.' : 'Integrated review findings.' } } },
  }))
  expect(requests).toHaveLength(2)
  expect(requests[1]?.messages).toContainEqual({ role: 'user', origin: 'harness', content: '[sub-agent events]\n[agent result title="Review" status=completed]\nreview findings\n[/agent result]' })
  expect(state.turnCount).toBe(1)
  expect(state.messages.filter(m => m.role === 'user')).toHaveLength(2)
  expect(events.filter(e => e.type === 'text').map(e => e.text)).toEqual(['The review is running.', '\n\n', 'Integrated review findings.'])
})

test('streaming loop persists joined subagent results before honoring a simultaneous parent cancellation', async () => {
  const ac = new AbortController()
  const state = createAgentState()
  const events = await collect(runTurn({ model: 'gpt-4o', state, userMessage: 'run a cancellable parallel review' }, {
    awaitAgentEvents: async () => { ac.abort(new Error('user interrupted after the child completed')); return ['[agent result title="Review" status=completed]\nfinished evidence\n[/agent result]'] },
    llm: { async *stream() { yield { content: 'The review is running.' } } },
  }, ac.signal))
  expect(state.messages).toContainEqual({ role: 'user', origin: 'harness', content: '[sub-agent events]\n[agent result title="Review" status=completed]\nfinished evidence\n[/agent result]' })
  expect(events.filter(e => e.type === 'text').map(e => e.text)).toEqual(['The review is running.'])
})

test('streaming loop joins detached subagents before a final tool-turn boundary can end the parent', async () => {
  const requests: CompletionRequest[] = []
  let waits = 0
  const events = await collect(runTurn({ maxToolTurns: 1, model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'delegate at the turn boundary' }, {
    awaitAgentEvents: async () => waits++ === 0 ? ['[agent result title="Boundary child" status=completed]\nchild report\n[/agent result]'] : [],
    llm: { async *stream(req) { requests.push(req); if (requests.length === 1) { yield { toolCalls: [readCall('spawn-at-boundary')] }; return } yield { content: 'Integrated boundary child report.' } } },
    toolExecutor: okExec,
  }))
  expect(waits).toBe(2)
  expect(requests).toHaveLength(2)
  expect(requests[1]?.tools).toBeUndefined()
  expect(requests[1]?.messages).toContainEqual({ role: 'user', origin: 'harness', content: '[sub-agent events]\n[agent result title="Boundary child" status=completed]\nchild report\n[/agent result]' })
  expect(events.filter(e => e.type === 'text').map(e => e.text)).toEqual(['Integrated boundary child report.'])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('default streaming loop executes more than twenty-five distinct tool calls', async () => {
  const requests: CompletionRequest[] = []
  const executed: string[] = []
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'read every distinct file needed' }, {
    llm: { async *stream(req) { requests.push(req); if (requests.length <= 30) { yield { toolCalls: [readCall(`default-${requests.length}`, `file-${requests.length}.ts`)] }; return } yield { content: 'Completed thirty distinct reads.' } } },
    toolExecutor: { async execute(c) { executed.push(c.id); return 'tool result' } },
  }))
  expect(requests).toHaveLength(31)
  expect(executed).toEqual(Array.from({ length: 30 }, (_, i) => `default-${i + 1}`))
  expect(events.filter(e => e.type === 'tool_start')).toHaveLength(30)
  expect(events.filter(e => e.type === 'tool_end')).toHaveLength(30)
  expect(events).toContainEqual({ type: 'text', text: 'Completed thirty distinct reads.' })
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', toolCallsCount: 30 })
})

test('default tool turns can exceed fifty without a hidden round ceiling', async () => {
  let calls = 0
  const executed: string[] = []
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'continue reading' }, {
    llm: { async *stream() { if (++calls <= 52) { yield { toolCalls: [readCall(`call-${calls}`, `file-${calls}.ts`)] }; return } yield { content: 'Finished after fifty-two productive tool rounds.' } } },
    toolExecutor: { async execute(c) { executed.push(c.id); return 'tool result' } },
  }))
  expect(calls).toBe(53)
  expect(executed).toEqual(Array.from({ length: 52 }, (_, i) => `call-${i + 1}`))
  expect(events.filter(e => e.type === 'tool_start')).toHaveLength(52)
  expect(events.filter(e => e.type === 'tool_end')).toHaveLength(52)
  expect(events).toContainEqual({ type: 'text', text: 'Finished after fifty-two productive tool rounds.' })
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', toolCallsCount: 52 })
})

test('streaming loop keeps the full tool result, timing, and cache usage in its native state', async () => {
  const full = 'x'.repeat(8_000)
  const state = createAgentState()
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [READ_FILE], userMessage: 'read the large file' }, {
    llm: toolThenText().llm, toolExecutor: { async execute() { return full } },
  }))
  const toolEnd = events.find(e => e.type === 'tool_end')
  expect(toolEnd).toMatchObject({ type: 'tool_end', result: { result: full, toolCallId: 'call-read', permitted: true } })
  if (!toolEnd || toolEnd.type !== 'tool_end') throw new Error('expected one tool result')
  expect(toolEnd.result.durationMs).toBeGreaterThanOrEqual(0)
  expect(state.messages).toContainEqual({ role: 'tool', name: 'ReadFile', tool_call_id: 'call-read', content: full })
  expect(state.totalInputTokens).toBe(12)
  expect(state.totalOutputTokens).toBe(14)
  expect(state.totalCacheReadTokens).toBe(3)
  expect(state.totalCacheCreationTokens).toBe(2)
})

test('unconfigured model tool calls emit an explicit error and let the model recover', async () => {
  const state = createAgentState()
  const requests: CompletionRequest[] = []
  const hiddenCall = toolCall('hidden_tool', { value: 'unexpected' }, 'call-hidden')
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [READ_FILE], userMessage: 'finish without hidden tools' }, {
    llm: { async *stream(req) { requests.push(req); if (requests.length === 1) { yield { toolCalls: [hiddenCall] }; return } yield { content: 'recovered without the unavailable tool' } } },
  }))
  const msg = 'Tool execution failed: hidden_tool was not configured for this turn.'
  expect(requests).toHaveLength(2)
  expect(events).toContainEqual(expect.objectContaining({ type: 'tool_end', result: expect.objectContaining({ name: 'hidden_tool', permitted: true, result: msg, toolCallId: 'call-hidden' }) }))
  expect(requests[1]?.messages).toContainEqual({ role: 'tool', name: 'hidden_tool', tool_call_id: 'call-hidden', content: msg })
  expect(state.messages).toContainEqual(expect.objectContaining({ role: 'assistant', tool_calls: [hiddenCall] }))
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', toolCallsCount: 1 })
})

test('unconfigured-tool stop hooks still publish the failure before terminating the turn', async () => {
  const events = await collect(runTurn({ model: 'gpt-4o', state: createAgentState(), tools: [READ_FILE], userMessage: 'do not use hidden tools' }, {
    llm: { async *stream() { yield { toolCalls: [toolCall('hidden_tool', {}, 'call-hidden-stop')] } } },
    onUnconfiguredToolCalls: () => 'stop',
  }))
  expect(events).toContainEqual(expect.objectContaining({ type: 'tool_end', result: expect.objectContaining({ result: 'Tool execution failed: hidden_tool was not configured for this turn.', toolCallId: 'call-hidden-stop' }) }))
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', toolCallsCount: 1 })
})

test('streaming loop backfills unrun tool calls when cancellation lands between tools', async () => {
  const ac = new AbortController()
  const executed: string[] = []
  const state = createAgentState()
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [READ_FILE], userMessage: 'read both files' }, {
    llm: { async *stream() { yield { toolCalls: [readCall('call-first'), readCall('call-second')] } } },
    toolExecutor: { async execute(c) { executed.push(c.id); ac.abort('cancel after first tool'); return 'first result' } },
  }, ac.signal))
  expect(executed).toEqual(['call-first'])
  expect(events.filter(e => e.type === 'tool_end')).toEqual([
    expect.objectContaining({ result: expect.objectContaining({ toolCallId: 'call-first', result: 'first result' }) }),
    expect.objectContaining({ result: expect.objectContaining({ toolCallId: 'call-second', result: 'Cancelled before execution.' }) }),
  ])
  expect(state.messages.filter(m => m.role === 'tool')).toHaveLength(2)
})

test('streaming loop retries transient provider failures through its injected retry policy', async () => {
  let calls = 0
  const delays: number[] = []
  const state = createAgentState()
  const events = await collect(runTurn({ model: 'gpt-4o', state, userMessage: 'retry the request' }, {
    delay: async ms => { delays.push(ms) },
    llm: { async *stream() { if (++calls < 3) throw new Error(`transient-${calls}`); yield { content: 'recovered response', usage: { inputTokens: 9, outputTokens: 4, reasoningTokens: 2 } } } },
    retryDelays: [0, 0],
  }))
  expect(calls).toBe(3)
  expect(delays).toEqual([0, 0])
  expect(events.filter(e => e.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, final: false, error: 'transient-1' }),
    expect.objectContaining({ attempt: 2, final: false, error: 'transient-2' }),
  ])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', apiCallsCount: 3, usageComplete: false })
  expect(state.totalApiCalls).toBe(3)
  expect(state.apiCallsComplete).toBe(true)
  expect(state.usageComplete).toBe(false)
  expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'recovered response' })
})

test('manual permission denial emits a structured result and does not execute the tool', async () => {
  let executions = 0
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'manual', state: createAgentState(), tools: [READ_FILE], userMessage: 'read the file' }, {
    llm: toolThenText().llm, toolExecutor: { async execute() { executions += 1; return 'unreachable' } },
  }))
  expect(executions).toBe(0)
  expect(events.some(e => e.type === 'permission_request')).toBe(true)
  expect(events).toContainEqual(expect.objectContaining({ type: 'tool_end', result: expect.objectContaining({ toolCallId: 'call-read', permitted: false }) }))
})

test('static policy denial cannot be overridden by the permission broker', async () => {
  let approvals = 0
  let executions = 0
  const events = await collect(runTurn({ agentId: 'restricted', model: 'gpt-4o', permissionMode: 'accept-all', state: createAgentState(), tools: [READ_FILE], userMessage: 'read the file' }, {
    llm: toolThenText().llm,
    permissionBroker: { async request() { approvals += 1; return 'approve' } },
    policy: new PolicyEngine({ agentPolicies: { restricted: new ToolPolicy({ deny: ['ReadFile'] }) } }),
    toolExecutor: { async execute() { executions += 1; return 'unreachable' } },
  }))
  expect(approvals).toBe(0)
  expect(executions).toBe(0)
  expect(events.some(e => e.type === 'permission_request')).toBe(false)
  expect(events).toContainEqual(expect.objectContaining({ type: 'tool_end', result: expect.objectContaining({ toolCallId: 'call-read', permitted: false }) }))
  expect(events.at(-1)).toEqual(expect.objectContaining({ type: 'turn_done' }))
})

test('cancellation while awaiting an injected approval broker never starts the tool', async () => {
  const ac = new AbortController()
  let executions = 0
  const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'manual', state: createAgentState(), tools: [READ_FILE], userMessage: 'read the file' }, {
    llm: toolThenText().llm,
    permissionBroker: { async request() { ac.abort('cancel while approval is open'); return 'approve' } },
    toolExecutor: { async execute() { executions += 1; return 'unreachable' } },
  }, ac.signal))
  expect(executions).toBe(0)
  expect(events.some(e => e.type === 'permission_request')).toBe(true)
  expect(events.some(e => e.type === 'tool_start')).toBe(false)
  expect(events).toContainEqual(expect.objectContaining({ type: 'tool_end', result: expect.objectContaining({ permitted: false, result: 'Cancelled before execution.', toolCallId: 'call-read' }) }))
  expect(events.at(-1)).toEqual(expect.objectContaining({ type: 'turn_done' }))
})

for (const failure of ['unknown certificate verification error', 'Unable to connect. Is the computer able to access the url?']) test(`network recovery outlives finite retries: ${failure}`, async () => {
  let calls = 0
  const delays: number[] = []
  const events = await collect(runTurn({ model: 'gpt-4o', state: createAgentState(), userMessage: 'hello' }, {
    llm: { async *stream(): AsyncGenerator<LlmDelta> { if (++calls < 8) throw new Error(failure); yield { content: 'back online' } } },
    retryDelays: [0], maxNetworkRetries: 7, delay: async ms => { delays.push(ms) },
  }))
  expect(calls).toBe(8)
  expect(delays).toEqual([1000, 2000, 4000, 8000, 16000, 30000, 30000])
  expect(events.filter(e => e.type === 'provider_retry')).toHaveLength(7)
  expect(events.at(-1)?.type).toBe('turn_done')
})

test('cancellation stops persistent network recovery', async () => {
  const ac = new AbortController()
  let calls = 0
  const events = await collect(runTurn({ model: 'gpt-4o', state: createAgentState(), userMessage: 'hello' }, {
    llm: { async *stream(): AsyncGenerator<LlmDelta> { calls++; throw new TypeError('fetch failed') } },
    delay: async () => { ac.abort(); throw ac.signal.reason },
  }, ac.signal))
  expect(calls).toBe(1)
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'aborted' })
})
