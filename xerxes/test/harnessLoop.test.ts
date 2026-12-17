// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import type { CompletionRequest, LlmDelta } from '../src/llms/client.js'
import { validateToolArguments } from '../src/runtime/argumentValidation.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn, SILENT_OVERFLOW_DISCARD_NOTICE, unconfiguredToolResult } from '../src/streaming/loop.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } })
const call = (name: string, id: string, args: JsonObject = {}): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })

async function collect(stream: AsyncGenerator<StreamEvent>): Promise<StreamEvent[]> {
  const out: StreamEvent[] = []
  for await (const event of stream) out.push(event)
  return out
}

const toolEnds = (events: readonly StreamEvent[]) => events.flatMap(e => e.type === 'tool_end' ? [e.result] : [])

describe('output-limit cut tool calls', () => {
  test.each(['length', 'max_tokens'])('a call cut off by finish reason %s is answered with a paired error and never run', async finishReason => {
    const ran: string[] = []
    let rounds = 0
    const state = createAgentState()
    const events = await collect(runTurn({ model: 'gpt-4o', maxTokens: 4096, permissionMode: 'accept-all', state, tools: [def('WriteFile')], userMessage: 'write' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        rounds += 1
        if (rounds === 1) { yield { toolCalls: [call('WriteFile', 'w1', { path: 'a', content: 'half' })], finishReason }; return }
        yield { content: 'reissued' }
      } },
      toolExecutor: { async execute(c) { ran.push(c.id); return 'ok' } },
    }))
    expect(ran).toEqual([])
    const [result] = toolEnds(events)
    expect(result).toMatchObject({ toolCallId: 'w1', permitted: true })
    expect(result?.result).toContain('arguments were cut off by the output limit')
    expect(result?.result).toContain('re-issue the call (split large writes')
    expect(state.messages.filter(m => m.role === 'tool').map(m => m.tool_call_id)).toEqual(['w1'])
  })
})

describe('unparseable native tool arguments', () => {
  test('a call carrying argumentsError is answered with a paired error and never run; siblings still run', async () => {
    const ran: string[] = []
    let rounds = 0
    const state = createAgentState()
    const bad: ToolCall = { ...call('WriteFile', 'bad', {}), argumentsError: 'invalid JSON: Unexpected token. Received: {"path": a' }
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('WriteFile'), def('ReadFile')], userMessage: 'go' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        rounds += 1
        if (rounds === 1) { yield { toolCalls: [bad, call('ReadFile', 'good', { path: 'a' })] }; return }
        yield { content: 'done' }
      } },
      toolExecutor: { async execute(c) { ran.push(c.id); return 'ok' } },
    }))
    expect(ran).toEqual(['good'])
    const result = toolEnds(events).find(r => r.toolCallId === 'bad')
    expect(result).toMatchObject({ permitted: true })
    expect(result?.result).toContain('Arguments for WriteFile could not be parsed (invalid JSON: Unexpected token. Received: {"path": a)')
    expect(result?.result).toContain('Re-issue the call')
    expect(events.some(e => e.type === 'tool_start' && e.call.id === 'bad')).toBe(false)
    expect(state.messages.filter(m => m.role === 'tool').map(m => m.tool_call_id)).toEqual(['bad', 'good'])
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })
})

describe('silent context overflow', () => {
  const runOverflow = async (contextWindow: number | undefined) => {
    const requests: CompletionRequest[] = []
    let reductions = 0
    const state = createAgentState()
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('ReadFile')], userMessage: 'go' }, {
      ...(contextWindow === undefined ? {} : { contextWindow }),
      reduceContext: async messages => { reductions += 1; return { messages: messages.slice(-1), tokensFreed: 500 } },
      llm: { async *stream(req): AsyncGenerator<LlmDelta> {
        requests.push(req)
        if (requests.length === 1) { yield { content: 'answer from a truncated prompt', usage: { inputTokens: 2_000, outputTokens: 5 } }; return }
        yield { content: 'real answer', usage: { inputTokens: 100, outputTokens: 5 } }
      } },
      toolExecutor: { async execute() { return 'ok' } },
    }))
    return { requests, reductions, state, events }
  }

  test('measured input above the window compacts once and redoes the round without keeping the reply', async () => {
    const { requests, reductions, state, events } = await runOverflow(1_000)
    expect(reductions).toBe(1)
    expect(requests).toHaveLength(2)
    expect(state.messages.some(m => m.content === 'answer from a truncated prompt')).toBe(false)
    expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'real answer' })
    expect(events.filter(e => e.type === 'compaction')).toHaveLength(2)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })

  test('a redo that drops already-streamed text emits one discard notice', async () => {
    const { events } = await runOverflow(1_000)
    const texts = events.flatMap(e => e.type === 'text' ? [e.text] : [])
    expect(texts.filter(t => t === SILENT_OVERFLOW_DISCARD_NOTICE)).toHaveLength(1)
    const noticeAt = texts.indexOf(SILENT_OVERFLOW_DISCARD_NOTICE)
    expect(texts.indexOf('answer from a truncated prompt')).toBeLessThan(noticeAt)
    expect(texts.indexOf('real answer')).toBeGreaterThan(noticeAt)
  })

  test('without a known window nothing changes', async () => {
    const { requests, reductions, state } = await runOverflow(undefined)
    expect(reductions).toBe(0)
    expect(requests).toHaveLength(1)
    expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'answer from a truncated prompt' })
  })
})

describe('null on optional parameters', () => {
  const schema = {
    type: 'object', additionalProperties: false, required: ['path', 'mode'],
    properties: { path: { type: 'string' }, mode: { type: ['string', 'null'] }, limit: { type: 'integer' }, tag: { type: 'string', nullable: true } },
  } as const
  test('null on a non-required, non-nullable field is treated as absent', () => {
    const r = validateToolArguments('ReadFile', { path: 'a', mode: 'x', limit: null }, schema)
    expect(r).toMatchObject({ ok: true, coerced: { path: 'a', mode: 'x' } })
    expect(r.coerced).not.toHaveProperty('limit')
  })
  test('null on a required field still fails, and an explicitly nullable field keeps its null', () => {
    expect(validateToolArguments('ReadFile', { path: null, mode: 'x' }, schema).ok).toBe(false)
    const kept = validateToolArguments('ReadFile', { path: 'a', mode: null }, schema)
    expect(kept.ok).toBe(true)
    expect(kept.coerced).toEqual({ path: 'a', mode: null })
    // OpenAPI `nullable: true` with `type: 'string'` accepts null and keeps it.
    expect(validateToolArguments('ReadFile', { path: 'a', mode: 'x', tag: null }, schema)).toMatchObject({ ok: true, coerced: { path: 'a', mode: 'x', tag: null } })
  })
})

describe('unconfigured tool names', () => {
  test('the result suggests close names and points at ToolSearchTool', () => {
    const text = unconfiguredToolResult('read_file', ['ReadFile', 'WriteFile', 'ToolSearchTool'])
    expect(text).toStartWith('Tool execution failed: read_file was not configured for this turn.')
    expect(text).toContain('"ReadFile"')
    expect(text).toContain('ToolSearchTool')
    expect(unconfiguredToolResult('hidden_tool', ['ReadFile'])).toBe('Tool execution failed: hidden_tool was not configured for this turn.')
  })

  test('a mixed batch still runs the valid calls and pairs every call with a result in order', async () => {
    const ran: string[] = []
    let rounds = 0
    const state = createAgentState()
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('ReadFile'), def('ToolSearchTool')], userMessage: 'go' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        rounds += 1
        if (rounds === 1) { yield { toolCalls: [call('Readfile_x', 'bad'), call('ReadFile', 'good', { path: 'a' })] }; return }
        yield { content: 'done' }
      } },
      toolExecutor: { async execute(c) { ran.push(c.id); return 'contents' } },
    }))
    expect(ran).toEqual(['good'])
    const results = toolEnds(events)
    expect(results.find(r => r.toolCallId === 'bad')?.result).toContain('"ReadFile"')
    expect(results.find(r => r.toolCallId === 'bad')?.result).toContain('ToolSearchTool')
    expect(state.messages.filter(m => m.role === 'tool').map(m => m.tool_call_id).sort()).toEqual(['bad', 'good'])
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })
})

describe('finite tool-round budget with wrap-up', () => {
  const run = async (maxToolTurns: number, toolBudgetWrapUp: boolean, graceReply: (req: CompletionRequest) => LlmDelta) => {
    const requests: CompletionRequest[] = []
    const state = createAgentState()
    const events = await collect(runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('ReadFile')], userMessage: 'loop', maxToolTurns, toolBudgetWrapUp }, {
      llm: { async *stream(req): AsyncGenerator<LlmDelta> {
        requests.push(req)
        if (req.tools?.length) { yield { toolCalls: [call('ReadFile', `r${requests.length}`, { path: `f${requests.length}` })] }; return }
        yield graceReply(req)
      } },
      toolExecutor: { async execute(c) { return `read ${c.id}` } },
    }))
    return { requests, state, events }
  }

  test('warns at 80%, grants one tool-free summary round, and ends as tool_budget_exhausted', async () => {
    const { requests, state, events } = await run(10, true, () => ({ content: 'Summary: partial progress.' }))
    expect(requests).toHaveLength(11)
    expect(requests.slice(0, 10).every(r => r.tools?.length === 1)).toBe(true)
    expect(requests[10]?.tools).toBeUndefined()
    const harness = state.messages.filter(m => m.role === 'user' && 'origin' in m && m.origin === 'harness').map(m => String(m.content))
    expect(harness).toHaveLength(2)
    expect(harness[0]).toContain('2 of 10 tool rounds left')
    expect(harness[1]).toContain('tools are now disabled')
    // Warning lands after round 8, before round 9's request.
    expect(JSON.stringify(requests[7]?.messages)).not.toContain('tool rounds left')
    expect(JSON.stringify(requests[8]?.messages)).toContain('2 of 10 tool rounds left')
    expect(events.filter(e => e.type === 'text').map(e => e.type === 'text' ? e.text : '').join('')).toContain('Summary: partial progress.')
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted', apiCallsCount: 11, toolCallsCount: 10 })
    expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Summary: partial progress.' })
  })

  test('a tool call during the grace round is answered, not run, and still ends as tool_budget_exhausted', async () => {
    const { requests, state, events } = await run(2, true, () => ({ toolCalls: [call('ReadFile', 'sneaky')] }))
    expect(requests).toHaveLength(3)
    const sneaky = toolEnds(events).find(r => r.toolCallId === 'sneaky')
    expect(sneaky?.result).toContain('tool-round budget is used up')
    expect(state.messages.filter(m => m.role === 'tool').map(m => m.tool_call_id)).toEqual(['r1', 'r2', 'sneaky'])
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })

  test('an output-limit cut in the summary round is regenerated and still ends with the summary', async () => {
    let cuts = 0
    const { requests, state, events } = await run(2, true, () => cuts++ === 0 ? { content: 'half a summ', finishReason: 'length' } : { content: 'Full summary.' })
    expect(requests).toHaveLength(4)
    expect(requests.slice(2).every(r => r.tools === undefined)).toBe(true)
    expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Full summary.' })
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })

  test('an objective-gate retry that spends the last round still gets the tool-free summary', async () => {
    const requests: CompletionRequest[] = []
    const state = createAgentState()
    const events = await collect(runTurn({ interactionMode: 'objective', model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [def('ReadFile')], userMessage: 'finish', maxToolTurns: 1, toolBudgetWrapUp: true }, {
      llm: { async *stream(req): AsyncGenerator<LlmDelta> {
        requests.push(req)
        yield { content: req.tools?.length ? 'I need to investigate more.' : 'Summary: not verified yet.' }
      } },
      toolExecutor: { async execute() { return 'ok' } },
    }))
    expect(requests).toHaveLength(2)
    expect(requests[1]?.tools).toBeUndefined()
    expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Summary: not verified yet.' })
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })

  test('without the opt-in a finite budget keeps its hard stop', async () => {
    const { requests, events } = await run(3, false, () => ({ content: 'never' }))
    expect(requests).toHaveLength(3)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })
})
