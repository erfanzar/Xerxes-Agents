// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { HookRunner } from '../src/extensions/hooks.js'
import { OpenAiCompatibleClient, type CompletionRequest, type LlmClient, type LlmDelta } from '../src/llms/client.js'
import { classifyError } from '../src/runtime/errorClassifier.js'
import { renderContextOverflowStopGuard } from '../src/runtime/interventions.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import {
  CONTEXT_OVERFLOW_STOP_TEXT,
  runTurn,
  StreamInactivityError,
  type ContextReduction,
} from '../src/streaming/loop.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const READ_FILE: ToolDefinition = {
  type: 'function',
  function: {
    name: 'ReadFile',
    description: 'Read a file.',
    parameters: { type: 'object', properties: { path: { type: 'string' } } },
  },
}

async function collect(events: AsyncIterable<StreamEvent>): Promise<StreamEvent[]> {
  const result: StreamEvent[] = []
  for await (const event of events) result.push(event)
  return result
}

test('proactive compaction runs again after tool results grow the same turn', async () => {
  const state = createAgentState()
  state.messages.push({ role: 'assistant', content: 'large initial history' })
  let requests = 0
  let reductions = 0
  const events = await collect(runTurn({ model: 'gpt-test', state, userMessage: 'continue', tools: [READ_FILE], permissionMode: 'accept-all' }, {
    contextCompactionDue: messages => messages.some(message => String(message.content).includes('large')),
    reduceContext: async messages => {
      reductions++
      return { messages: messages.map(message => ({ ...message, content: String(message.content).replaceAll('large', 'small') })), tokensFreed: 100 }
    },
    llm: { async *stream(request) {
      expect(request.messages.some(message => String(message.content).includes('large'))).toBe(false)
      requests++
      if (requests < 3) yield { toolCalls: [{ id: `read-${requests}`, type: 'function', function: { name: 'ReadFile', arguments: { path: 'file' } } }] }
      else yield { content: 'done' }
    } },
    toolExecutor: { execute: async () => 'large tool output' },
  }))
  expect(reductions).toBe(3)
  expect(events.filter(event => event.type === 'compaction')).toEqual(Array.from({ length: 3 }, () => [{ type: 'compaction' as const, active: true }, { type: 'compaction' as const, active: false, compacted: true }]).flat())
  expect(requests).toBe(3)
  expect(events.filter(event => event.type === 'turn_done')).toHaveLength(1)
})

test('failed proactive compaction prevents an oversized provider call and preserves history', async () => {
  const state = createAgentState()
  let requests = 0
  const events = await collect(runTurn({ model: 'gpt-test', state, userMessage: 'important request' }, {
    contextCompactionDue: () => true,
    reduceContext: async () => { throw new Error('summary service unavailable') },
    llm: { async *stream() { requests++; yield { content: 'must not run' } } },
  }))
  expect(requests).toBe(0)
  expect(events.filter(event => event.type === 'compaction')).toEqual([{ type: 'compaction', active: true }, { type: 'compaction', active: false }])
  expect(state.messages[0]?.content).toBe('important request')
  expect(events.some(event => event.type === 'provider_retry' && event.error.includes('summary service unavailable'))).toBe(true)
  expect(events.filter(event => event.type === 'turn_done')).toHaveLength(1)
})

test('proactive compaction that frees tokens continues the turn even when retained tail stays above the soft threshold', async () => {
  const state = createAgentState()
  state.messages.push({ role: 'assistant', content: 'long history above soft threshold' })
  let requests = 0
  let reductions = 0
  const events = await collect(runTurn({ model: 'gpt-test', state, userMessage: 'continue', tools: [READ_FILE], permissionMode: 'accept-all' }, {
    // Still above soft threshold (e.g. 71% vs 60% trigger) even after compaction freed tokens.
    contextCompactionDue: () => true,
    reduceContext: async messages => {
      reductions++
      return { messages: [...messages.slice(-1)], tokensFreed: 25_000 }
    },
    llm: { async *stream() {
      requests++
      if (requests === 1) yield { toolCalls: [{ id: 'read-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'a.ts' } } }] }
      else yield { content: 'finished cleanly' }
    } },
    toolExecutor: { execute: async () => 'ok' },
  }))
  expect(reductions).toBe(1)
  expect(requests).toBe(2)
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  expect(events.some(event => event.type === 'text' && event.text.includes('finished cleanly'))).toBe(true)
})

test('proactive compaction that reports nothingToCompact proceeds to the model instead of failing the turn', async () => {
  const state = createAgentState()
  let requests = 0
  let reductions = 0
  const events = await collect(runTurn({ model: 'gpt-test', state, userMessage: 'continue' }, {
    contextCompactionDue: () => true,
    reduceContext: async messages => {
      reductions++
      return { messages, tokensFreed: 0, nothingToCompact: true }
    },
    llm: { async *stream() { requests++; yield { content: 'all good' } } },
  }))
  expect(reductions).toBe(1)
  expect(requests).toBe(1)
  expect(events.filter(event => event.type === 'compaction')).toEqual([
    { type: 'compaction', active: true },
    { type: 'compaction', active: false },
  ])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
})

test('tool calls emitted across separate deltas are assembled without duplicating cumulative batches', async () => {
  class SplitToolCallClient implements LlmClient {
    calls = 0

    async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
      this.calls += 1
      if (request.messages.some(message => message.role === 'tool')) {
        yield { content: 'done', usage: { inputTokens: 1, outputTokens: 1 } }
        return
      }
      const first = {
        id: 'call-first',
        type: 'function' as const,
        function: { name: 'ReadFile', arguments: { path: 'first.ts' } },
      }
      const second = {
        id: 'call-second',
        type: 'function' as const,
        function: { name: 'ReadFile', arguments: { path: 'second.ts' } },
      }
      yield { toolCalls: [first] }
      yield { toolCalls: [second] }
    }
  }

  const executed: string[] = []
  const state = createAgentState()
  const events = await collect(runTurn({
    model: 'gpt-4o',
    permissionMode: 'accept-all',
    state,
    tools: [READ_FILE],
    userMessage: 'read both files',
  }, {
    llm: new SplitToolCallClient(),
    toolExecutor: {
      async execute(call): Promise<string> {
        executed.push(String(call.function.arguments.path))
        return 'ok'
      },
    },
  }))

  expect(executed).toEqual(['first.ts', 'second.ts'])
  expect(events.filter(event => event.type === 'tool_start')).toHaveLength(2)
  const assistantToolMessage = state.messages.find(
    message => message.role === 'assistant' && message.tool_calls !== undefined,
  )
  expect(assistantToolMessage?.role === 'assistant' ? assistantToolMessage.tool_calls : undefined)
    .toHaveLength(2)
})

test('a retried provider attempt drops partial text, thinking, and stale tool calls', async () => {
  class MidStreamFailureClient implements LlmClient {
    calls = 0

    async *stream(): AsyncGenerator<LlmDelta> {
      this.calls += 1
      if (this.calls === 1) {
        yield { content: 'stale partial text' }
        yield { thinking: 'stale rationale' }
        yield {
          toolCalls: [{
            id: 'call-stale',
            type: 'function',
            function: { name: 'ReadFile', arguments: { path: 'stale.ts' } },
          }],
        }
        throw new Error('transient connection drop')
      }
      yield { content: 'clean response', usage: { inputTokens: 4, outputTokens: 2 } }
    }
  }

  const client = new MidStreamFailureClient()
  const state = createAgentState()
  let executions = 0
  const events = await collect(runTurn({
    model: 'gpt-4o',
    permissionMode: 'accept-all',
    state,
    tools: [READ_FILE],
    userMessage: 'read then fail',
  }, {
    llm: client,
    retryDelays: [0],
    toolExecutor: {
      async execute(): Promise<string> {
        executions += 1
        return 'unreachable'
      },
    },
  }))

  expect(client.calls).toBe(2)
  expect(executions).toBe(0)
  expect(events.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, final: false }),
  ])
  // Text streams inline as the provider emits it, so the failed attempt's
  // partial text and thinking were already delivered live before the retry.
  // They must still be dropped everywhere it matters: never persisted, never
  // re-emitted by the retry, and no stale tool call executed.
  expect(events.filter(event => event.type === 'text').map(event => event.text)).toEqual([
    'stale partial text',
    'clean response',
  ])
  expect(events.filter(event => event.type === 'thinking').map(event => event.text)).toEqual([
    'stale rationale',
  ])
  const assistant = state.messages.filter(message => message.role === 'assistant')
  expect(assistant).toHaveLength(1)
  expect(assistant[0]).toMatchObject({ content: 'clean response' })
  expect(assistant[0]).not.toHaveProperty('thinking')
  expect(assistant[0]).not.toHaveProperty('tool_calls')
  expect(state.messages.some(message => message.role === 'tool')).toBe(false)
  expect(state.thinkingContent).toEqual([''])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('a provider stream that ends before its terminal event is retried, not failed', async () => {
  const encoder = new TextEncoder()
  let calls = 0
  const llm = new OpenAiCompatibleClient({
    providerName: 'openai',
    apiKey: 'test-key',
    baseUrl: 'https://api.openai.com/v1',
    fetchImplementation: async () => {
      calls += 1
      const frames = calls === 1
        // A proxy idle cutoff: the body ends cleanly mid-reply.
        ? ['data: {"choices":[{"delta":{"content":"Half an"}}]}\n\n']
        : ['data: {"choices":[{"delta":{"content":"Half an answer."},"finish_reason":"stop"}]}\n\n', 'data: [DONE]\n\n']
      return new Response(new ReadableStream({
        start(controller) {
          for (const frame of frames) controller.enqueue(encoder.encode(frame))
          controller.close()
        },
      }))
    },
  })
  const state = createAgentState()

  const events = await collect(runTurn(
    { model: 'gpt-4o', state, userMessage: 'hi' },
    { delay: async () => undefined, llm, retryDelays: [0, 0] },
  ))

  expect(calls).toBe(2)
  expect(events.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, final: false }),
  ])
  expect(state.messages.at(-1)).toMatchObject({ role: 'assistant', content: 'Half an answer.' })
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('auth and validation failures fail immediately while 5xx failures retry', async () => {
  class StatusClient implements LlmClient {
    calls = 0

    constructor(private readonly failures: readonly string[]) {}

    async *stream(): AsyncGenerator<LlmDelta> {
      this.calls += 1
      const failure = this.failures[this.calls - 1]
      if (failure !== undefined) {
        throw new Error(failure)
      }
      yield { content: 'recovered', usage: { inputTokens: 1, outputTokens: 1 } }
    }
  }

  const auth = new StatusClient(['stream request failed (401): invalid api key'])
  const authState = createAgentState()
  const authEvents = await collect(runTurn(
    { model: 'gpt-4o', state: authState, userMessage: 'hi' },
    { delay: async () => undefined, llm: auth, retryDelays: [0, 0] },
  ))
  expect(auth.calls).toBe(1)
  expect(authEvents.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, final: true }),
  ])
  // Terminal failures surface as an explicit error event, not as a persisted
  // assistant message that would pollute the durable transcript.
  expect(authEvents.filter(event => event.type === 'text').map(event => event.text)).toEqual([
    '[Error: stream request failed (401): invalid api key]',
  ])
  expect(authState.messages.some(message => String(message.content).includes('[Error:'))).toBe(false)
  expect(authState.messages.at(-1)).toMatchObject({ role: 'user', content: 'hi' })
  expect(authEvents.at(-1)).toMatchObject({ type: 'turn_done' })

  const validation = new StatusClient(['stream request failed (400): malformed request'])
  const validationEvents = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'hi' },
    { delay: async () => undefined, llm: validation, retryDelays: [0, 0] },
  ))
  expect(validation.calls).toBe(1)
  expect(validationEvents.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, final: true }),
  ])

  const server = new StatusClient(['stream request failed (500): internal error'])
  const serverEvents = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'hi' },
    { delay: async () => undefined, llm: server, retryDelays: [0, 0] },
  ))
  expect(server.calls).toBe(2)
  expect(serverEvents.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, final: false }),
  ])
  expect(serverEvents.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('a provider Retry-After hint overrides the configured retry delay', async () => {
  class RateLimitedClient implements LlmClient {
    calls = 0

    async *stream(): AsyncGenerator<LlmDelta> {
      this.calls += 1
      if (this.calls === 1) {
        throw new Error('Rate limit exceeded. Retry after 2 seconds')
      }
      yield { content: 'recovered', usage: { inputTokens: 1, outputTokens: 1 } }
    }
  }

  const delays: number[] = []
  const events = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'hi' },
    {
      delay: async milliseconds => {
        delays.push(milliseconds)
      },
      llm: new RateLimitedClient(),
      retryDelays: [0],
    },
  ))

  expect(delays).toEqual([2_000])
  expect(events.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, delay: 2_000, final: false }),
  ])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('the inactivity watchdog aborts a stalled stream and the retry starts clean', async () => {
  class StalledThenHealthyClient implements LlmClient {
    calls = 0

    async *stream(_request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
      this.calls += 1
      if (this.calls === 1) {
        yield { content: 'stale chunk' }
        await new Promise<void>((resolve) => {
          signal?.addEventListener('abort', () => resolve(), { once: true })
        })
        throw new Error('stream aborted after stall')
      }
      yield { content: 'healthy response', usage: { inputTokens: 3, outputTokens: 2 } }
    }
  }

  const client = new StalledThenHealthyClient()
  const state = createAgentState()
  const events = await collect(runTurn(
    { model: 'gpt-4o', state, userMessage: 'wait out the stall' },
    { llm: client, retryDelays: [0], streamInactivityTimeoutMs: 25 },
  ))

  expect(client.calls).toBe(2)
  const retries = events.filter(event => event.type === 'provider_retry')
  expect(retries).toHaveLength(1)
  expect(retries[0]).toMatchObject({ attempt: 1, final: false })
  expect(String((retries[0] as { error?: string } | undefined)?.error)).toContain('stalled')
  expect(state.messages.filter(message => message.role === 'assistant')).toEqual([
    expect.objectContaining({ content: 'healthy response' }),
  ])
  expect(classifyError(new StreamInactivityError(25)).retryable).toBe(true)
})

test('a stalled stream waits for the network past the attempt limit, and recovers when it returns', async () => {
  // A dropped connection reads as silence: a half-open socket, or Claude Code
  // retrying the API by itself. Five tries and a failed task was too little;
  // it now waits like a refused connection does, until the provider answers.
  class StallsThenAnswers implements LlmClient {
    calls = 0
    async *stream(_request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
      this.calls += 1
      if (this.calls <= 6) {
        await new Promise<void>((resolve) => { signal?.addEventListener('abort', () => resolve(), { once: true }) })
        return
      }
      yield { content: 'back online', usage: { inputTokens: 1, outputTokens: 1 } }
    }
  }
  const client = new StallsThenAnswers()
  const state = createAgentState()
  const waits: number[] = []
  const events = await collect(runTurn(
    { model: 'gpt-4o', state, userMessage: 'keep going' },
    { llm: client, retryDelays: [10], streamInactivityTimeoutMs: 25, delay: async (ms: number) => { waits.push(ms) } },
  ))
  expect(client.calls).toBe(7)
  const retries = events.filter(event => event.type === 'provider_retry')
  expect(retries).toHaveLength(6)
  // Network retries carry no attempt ceiling and back off.
  expect(retries.every(event => (event as { maxAttempts?: number }).maxAttempts === 0 && !(event as { final?: boolean }).final)).toBe(true)
  expect(waits).toEqual([1_000, 2_000, 4_000, 8_000, 16_000, 30_000])
  expect(state.messages.filter(message => message.role === 'assistant')).toEqual([expect.objectContaining({ content: 'back online' })])
})

test('a stream that stays stalled waits until the person stops the task, without a fabricated error', async () => {
  class AlwaysStalledClient implements LlmClient {
    calls = 0
    async *stream(_request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
      this.calls += 1
      yield { content: 'partial ' }
      await new Promise<void>((resolve) => { signal?.addEventListener('abort', () => resolve(), { once: true }) })
    }
  }
  const client = new AlwaysStalledClient()
  const state = createAgentState()
  const stop = new AbortController()
  const events = await collect(runTurn(
    { model: 'gpt-4o', state, userMessage: 'stall forever' },
    { llm: client, retryDelays: [], streamInactivityTimeoutMs: 25, delay: async () => { if (client.calls >= 5) stop.abort() } },
    stop.signal,
  ))
  expect(client.calls).toBeGreaterThanOrEqual(5)
  expect(events.filter(event => event.type === 'text').some(event => String(event.text).includes('[Error'))).toBe(false)
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('plugin hooks fire in turn order and before_tool_call mutates tool arguments', async () => {
  class ToolThenTextClient implements LlmClient {
    async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
      if (request.messages.some(message => message.role === 'tool')) {
        yield { content: 'done', usage: { inputTokens: 1, outputTokens: 1 } }
        return
      }
      yield {
        toolCalls: [{
          id: 'call-hooks',
          type: 'function',
          function: { name: 'ReadFile', arguments: { path: 'original.ts' } },
        }],
        usage: { inputTokens: 1, outputTokens: 1 },
      }
    }
  }

  const hookRunner = new HookRunner()
  const fired: string[] = []
  hookRunner.register('on_turn_start', () => {
    fired.push('on_turn_start')
  })
  hookRunner.register('before_tool_call', payload => {
    fired.push('before_tool_call')
    return { ...(payload.arguments as Record<string, unknown>), path: 'mutated.ts' }
  })
  hookRunner.register('after_tool_call', () => {
    fired.push('after_tool_call')
  })
  hookRunner.register('tool_result_persist', () => {
    fired.push('tool_result_persist')
  })
  hookRunner.register('on_error', () => {
    fired.push('on_error')
  })
  hookRunner.register('on_turn_end', () => {
    fired.push('on_turn_end')
  })

  const executedInputs: unknown[] = []
  const state = createAgentState()
  const events = await collect(runTurn({
    agentId: 'hooks-agent',
    model: 'gpt-4o',
    permissionMode: 'accept-all',
    sessionId: 'hooks-session',
    state,
    tools: [READ_FILE],
    userMessage: 'read the file',
  }, {
    hookRunner,
    llm: new ToolThenTextClient(),
    toolExecutor: {
      async execute(call): Promise<string> {
        executedInputs.push(call.function.arguments)
        return 'file body'
      },
    },
  }))

  expect(fired).toEqual([
    'on_turn_start',
    'before_tool_call',
    'after_tool_call',
    'tool_result_persist',
    'on_turn_end',
  ])
  expect(executedInputs).toEqual([{ path: 'mutated.ts' }])
  expect(state.messages.find(message => message.role === 'tool')).toMatchObject({
    content: 'file body',
    tool_call_id: 'call-hooks',
  })
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('before_tool_call mutation is authorized as the exact effective call', async () => {
  const hookRunner = new HookRunner()
  hookRunner.register('before_tool_call', payload => ({
    ...(payload.arguments as Record<string, unknown>),
    path: 'mutated.ts',
  }))

  const permissionInputs: unknown[] = []
  const executedInputs: unknown[] = []
  const events = await collect(runTurn({
    model: 'gpt-4o',
    permissionMode: 'manual',
    state: createAgentState(),
    tools: [READ_FILE],
    userMessage: 'read the file',
  }, {
    hookRunner,
    llm: new (class implements LlmClient {
      private calls = 0

      async *stream(): AsyncGenerator<LlmDelta> {
        this.calls += 1
        if (this.calls === 1) {
          yield {
            toolCalls: [{
              id: 'call-mutated-auth',
              type: 'function',
              function: { name: 'ReadFile', arguments: { path: 'original.ts' } },
            }],
          }
          return
        }
        yield { content: 'done' }
      }
    })(),
    permissionBroker: {
      async request(request): Promise<'approve'> {
        permissionInputs.push(request.inputs)
        expect(request.toolCall.function.arguments).toEqual({ path: 'mutated.ts' })
        return 'approve'
      },
    },
    toolExecutor: {
      async execute(call): Promise<string> {
        executedInputs.push(call.function.arguments)
        return 'body'
      },
    },
  }))

  expect(permissionInputs).toEqual([{ path: 'mutated.ts' }])
  expect(executedInputs).toEqual([{ path: 'mutated.ts' }])
  expect(events.filter(event => event.type === 'permission_request')).toHaveLength(1)
})

test('tool_permission_check denial and failure prevent execution', async () => {
  for (const scenario of [
    {
      expectedReason: 'extension denied this path',
      hook: () => ({ allow: false, reason: 'extension denied this path' }),
    },
    {
      expectedReason: 'permission hook failed: permission database unavailable',
      hook: () => { throw new Error('permission database unavailable') },
    },
  ]) {
    const hookRunner = new HookRunner()
    hookRunner.register('tool_permission_check', scenario.hook)
    let executions = 0
    const events = await collect(runTurn({
      maxConsecutiveDenials: 1,
      model: 'gpt-4o',
      permissionMode: 'accept-all',
      state: createAgentState(),
      tools: [READ_FILE],
      userMessage: 'read the file',
    }, {
      hookRunner,
      llm: {
        async *stream(): AsyncGenerator<LlmDelta> {
          yield {
            toolCalls: [{
              id: 'call-extension-denied',
              type: 'function',
              function: { name: 'ReadFile', arguments: { path: 'secret.ts' } },
            }],
          }
        },
      },
      toolExecutor: {
        async execute(): Promise<string> {
          executions += 1
          return 'unreachable'
        },
      },
    }))

    expect(executions).toBe(0)
    expect(events.filter(event => event.type === 'tool_start')).toEqual([])
    expect(events.filter(event => event.type === 'tool_end')).toHaveLength(1)
    expect(events.filter(event => event.type === 'tool_end')[0]).toMatchObject({
      result: { permitted: false },
    })
    const denialText = events
      .filter(event => event.type === 'tool_end')
      .map(event => event.result.result)
      .join('')
    // Says who refused and what to do instead of retrying.
    expect(denialText).toContain('Permission denied for ReadFile by a configured hook.')
    expect(denialText).toContain('Do not retry it unchanged')
    expect(denialText).toContain(scenario.expectedReason)
  }
})

test('on_error fires once for a terminal provider failure with the classified kind', async () => {
  class AlwaysUnauthorizedClient implements LlmClient {
    async *stream(): AsyncGenerator<LlmDelta> {
      throw new Error('stream request failed (401): unauthorized')
    }
  }

  const hookRunner = new HookRunner()
  const errors: Record<string, unknown>[] = []
  hookRunner.register('on_error', payload => {
    errors.push(payload)
  })

  await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'fail' },
    { hookRunner, llm: new AlwaysUnauthorizedClient(), retryDelays: [0, 0] },
  ))

  expect(errors).toHaveLength(1)
  expect(errors[0]).toMatchObject({ attempt: 1, kind: 'auth' })
})

class OverflowThenHealthyClient implements LlmClient {
  readonly requests: CompletionRequest[] = []

  async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
    this.requests.push(request)
    if (this.requests.length === 1) {
      throw new Error('prompt is too long: 312000 tokens > 200000 maximum')
    }
    yield { content: 'recovered on the smaller prompt', usage: { inputTokens: 5, outputTokens: 4 } }
  }
}

test('an injected reducer relieves a context overflow and retries without spending a retry slot', async () => {
  const client = new OverflowThenHealthyClient()
  const state = createAgentState()
  const seen: number[] = []
  // No retry delays at all: any recovery here proves the reduction retry is not
  // drawn from the ordinary transient-failure budget.
  const events = await collect(runTurn(
    { model: 'gpt-4o', state, userMessage: 'summarize the whole session' },
    {
      llm: client,
      retryDelays: [],
      reduceContext: async (messages): Promise<ContextReduction> => {
        seen.push(messages.length)
        const kept: ChatMessage[] = [{ role: 'user', content: 'summarize the whole session' }]
        return { messages: kept, tokensFreed: 120_000 }
      },
    },
  ))

  expect(seen).toEqual([1])
  expect(client.requests).toHaveLength(2)
  expect(events.filter(event => event.type === 'provider_retry')).toEqual([
    expect.objectContaining({ attempt: 1, delay: 0, final: false }),
  ])
  expect(state.messages).toEqual([
    { role: 'user', content: 'summarize the whole session' },
    { role: 'assistant', content: 'recovered on the smaller prompt' },
  ])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
})

test('a reducer runs at most once per overflowing request and a repeat overflow reports the remedy', async () => {
  class AlwaysOverflowingClient implements LlmClient {
    calls = 0

    async *stream(): AsyncGenerator<LlmDelta> {
      this.calls += 1
      throw new Error('prompt is too long: 312000 tokens > 200000 maximum')
    }
  }

  const client = new AlwaysOverflowingClient()
  const state = createAgentState()
  let reductions = 0
  const events = await collect(runTurn(
    { model: 'gpt-4o', state, userMessage: 'keep going' },
    {
      llm: client,
      retryDelays: [],
      reduceContext: async (messages): Promise<ContextReduction> => {
        reductions += 1
        return { messages, tokensFreed: 5_000 }
      },
    },
  ))

  expect(reductions).toBe(1)
  expect(client.calls).toBe(2)
  expect(events.filter(event => event.type === 'text').map(event => event.text)).toEqual([
    renderContextOverflowStopGuard('the compacted conversation still did not fit'),
  ])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'context_overflow' })
})

test('an overflow with no reducer names the remedy instead of echoing the provider string', async () => {
  class OverflowingClient implements LlmClient {
    async *stream(): AsyncGenerator<LlmDelta> {
      throw new Error('prompt is too long: 312000 tokens > 200000 maximum')
    }
  }

  const events = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'keep going' },
    { llm: new OverflowingClient(), retryDelays: [] },
  ))

  const texts = events.filter(event => event.type === 'text').map(event => event.text)
  expect(texts).toEqual([CONTEXT_OVERFLOW_STOP_TEXT])
  expect(texts[0]).not.toContain('312000')
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'context_overflow' })
})

test('a reducer that frees nothing falls through to the overflow remedy', async () => {
  class OverflowingClient implements LlmClient {
    calls = 0

    async *stream(): AsyncGenerator<LlmDelta> {
      this.calls += 1
      throw new Error('prompt is too long: 312000 tokens > 200000 maximum')
    }
  }

  const client = new OverflowingClient()
  const events = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'keep going' },
    {
      llm: client,
      retryDelays: [],
      reduceContext: async (messages): Promise<ContextReduction> => ({ messages, tokensFreed: 0 }),
    },
  ))

  expect(client.calls).toBe(1)
  expect(events.filter(event => event.type === 'text').map(event => event.text)).toEqual([
    renderContextOverflowStopGuard('it freed no space'),
  ])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'context_overflow' })
})

test('a compaction that fails is named in the overflow stop instead of being dropped', async () => {
  class OverflowingClient implements LlmClient {
    calls = 0

    async *stream(): AsyncGenerator<LlmDelta> {
      this.calls += 1
      throw new Error('Client claude-code: Prompt is too long')
    }
  }

  const client = new OverflowingClient()
  const events = await collect(runTurn(
    { model: 'claude-code/opus', state: createAgentState(), userMessage: 'keep going' },
    {
      llm: client,
      retryDelays: [],
      reduceContext: async () => { throw new Error('Automatic context compaction failed: Client claude-code: Prompt is too long. Original conversation retained.') },
    },
  ))

  expect(client.calls).toBe(1)
  const [text] = events.filter(event => event.type === 'text').map(event => event.text)
  expect(text).toStartWith('[Stopped: the conversation no longer fits in this model\'s context window. Automatic compaction could not make room: Automatic context compaction failed: Client claude-code: Prompt is too long. Original conversation retained. Run /compact')
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'context_overflow' })
})

test('a terminal provider failure reports provider_failed rather than a context remedy', async () => {
  class UnauthorizedClient implements LlmClient {
    async *stream(): AsyncGenerator<LlmDelta> {
      throw new Error('stream request failed (401): invalid api key')
    }
  }

  const events = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'hi' },
    { llm: new UnauthorizedClient(), retryDelays: [] },
  ))

  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'provider_failed' })
})

test.each([0, -1, Number.POSITIVE_INFINITY, Number.NaN])('cancellation remains responsive with watchdog disabled (%s)', async timeout => {
  const controller = new AbortController()
  let started!: () => void
  let release!: () => void
  const waiting = new Promise<void>(resolve => { started = resolve })
  const blocked = new Promise<void>(resolve => { release = resolve })
  const events: StreamEvent[] = []
  const pending = collect(runTurn(
    { model: 'm', state: createAgentState(), userMessage: 'go' },
    { llm: { async *stream() { started(); await blocked; yield { content: 'too late' } } }, streamInactivityTimeoutMs: timeout, retryDelays: [] },
    controller.signal,
  )).then(result => { events.push(...result); return 'finished' })
  await waiting
  controller.abort(new Error('user cancelled'))
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const result = await Promise.race([pending, new Promise<string>(resolve => { timer = setTimeout(() => resolve('stuck'), 100) })])
    expect(result).toBe('finished')
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'aborted' })
    expect(events.some(event => event.type === 'text' && event.text.includes('too late'))).toBe(false)
  } finally {
    clearTimeout(timer)
    release()
    await pending
  }
})

test('provider wait is visible before a silent request and cleared on failure', async () => {
  const release = Promise.withResolvers<void>()
  const events: StreamEvent[] = []
  const pending = (async () => {
    for await (const event of runTurn({ model: 'test', state: createAgentState(), userMessage: 'hello' }, {
      retryDelays: [],
      llm: { async *stream() { await release.promise; throw new Error('invalid request'); yield { content: 'unreachable' } } },
    })) events.push(event)
  })()
  await new Promise(resolve => setTimeout(resolve, 10))
  // The wait carries a rough size of what the model must read first.
  const waiting = { type: 'provider_wait' as const, active: true, promptTokens: expect.any(Number) as number }
  expect(events.filter(event => event.type === 'provider_wait')).toEqual([waiting])
  const firstWait = events.find(event => event.type === 'provider_wait')
  expect(firstWait?.type === 'provider_wait' ? firstWait.promptTokens : 0).toBeGreaterThan(0)
  release.resolve()
  await pending
  expect(events.filter(event => event.type === 'provider_wait')).toEqual([waiting, { type: 'provider_wait', active: false }])
})

test('a later overflow in the same turn is relieved again after a round completes', async () => {
  // A goal round runs for hours: the history it compacted once outgrows the
  // window again, and a turn-wide one-shot reducer left that second overflow
  // to end the goal as blocked.
  let calls = 0
  let reductions = 0
  const overflowOn = new Set([1, 3])
  const events = await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'keep going', tools: [READ_FILE], permissionMode: 'accept-all' },
    {
      llm: { async *stream() {
        calls += 1
        if (overflowOn.has(calls)) throw new Error('prompt is too long: 1001487 tokens > 1000000 maximum')
        if (calls === 2) yield { toolCalls: [{ id: 'read-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'file' } } }] }
        else yield { content: 'done' }
      } },
      retryDelays: [],
      toolExecutor: { execute: async () => 'tool output' },
      reduceContext: async (messages): Promise<ContextReduction> => {
        reductions += 1
        return { messages, tokensFreed: 5_000 }
      },
    },
  ))

  expect(reductions).toBe(2)
  expect(calls).toBe(4)
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
})

test('the compaction check sees the provider count of the previous round prompt', async () => {
  let calls = 0
  const observed: Array<number | undefined> = []
  await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'keep going', tools: [READ_FILE], permissionMode: 'accept-all' },
    {
      llm: { async *stream() {
        calls += 1
        const usage = { inputTokens: 10, outputTokens: 5, cacheReadTokens: 900, cacheCreationTokens: 90 }
        if (calls < 3) yield { toolCalls: [{ id: `read-${calls}`, type: 'function', function: { name: 'ReadFile', arguments: { path: 'file' } } }], usage }
        else yield { content: 'done', usage }
      } },
      toolExecutor: { execute: async () => 'tool output' },
      contextCompactionDue: (_messages, observedPromptTokens) => {
        observed.push(observedPromptTokens)
        return false
      },
      reduceContext: async (messages): Promise<ContextReduction> => ({ messages, tokensFreed: 0 }),
    },
  ))

  // Fresh input, cache reads, and cache writes together are the whole prompt.
  expect(observed).toEqual([undefined, 1_000, 1_000])
})

test('a mid-round reduction withholds that round count from the next compaction check', async () => {
  let calls = 0
  const observed: Array<number | undefined> = []
  await collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'keep going', tools: [READ_FILE], permissionMode: 'accept-all' },
    {
      llm: { async *stream() {
        calls += 1
        if (calls === 1) throw new Error('prompt is too long: 1001487 tokens > 1000000 maximum')
        const usage = { inputTokens: 40, outputTokens: 5 }
        if (calls === 2) yield { toolCalls: [{ id: 'read-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'file' } } }], usage }
        else yield { content: 'done', usage }
      } },
      retryDelays: [],
      toolExecutor: { execute: async () => 'tool output' },
      contextCompactionDue: (_messages, observedPromptTokens) => {
        observed.push(observedPromptTokens)
        return false
      },
      reduceContext: async (messages): Promise<ContextReduction> => ({ messages, tokensFreed: 5_000 }),
    },
  ))

  // Round one's count measured the reduced history, not the one the host estimated.
  expect(observed).toEqual([undefined, undefined])
})

test('stopping a turn does not wait for a tool that ignores its signal', async () => {
  const controller = new AbortController()
  let toolStarted!: () => void
  const started = new Promise<void>(resolve => { toolStarted = resolve })
  let release!: () => void
  const stalled = new Promise<string>(resolve => { release = () => resolve('late output') })
  const turn = collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'wait on the build', tools: [READ_FILE], permissionMode: 'accept-all' },
    {
      llm: { async *stream() {
        yield { toolCalls: [{ id: 'read-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'file' } } }] }
      } },
      toolExecutor: { execute: async () => {
        toolStarted()
        return stalled
      } },
    },
    controller.signal,
  ))
  await started
  controller.abort()
  const outcome = await Promise.race([turn.then(() => 'settled'), Bun.sleep(4_000).then(() => 'still waiting')])
  release()
  expect(outcome).toBe('settled')
  expect((await turn).at(-1)).toMatchObject({ type: 'turn_done', reason: 'aborted' })
})

test('a tool that must finish is still awaited after a stop', async () => {
  const controller = new AbortController()
  let toolStarted!: () => void
  const started = new Promise<void>(resolve => { toolStarted = resolve })
  let finished = false
  const turn = collect(runTurn(
    { model: 'gpt-4o', state: createAgentState(), userMessage: 'write it', tools: [READ_FILE], permissionMode: 'accept-all' },
    {
      llm: { async *stream() {
        yield { toolCalls: [{ id: 'read-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'file' } } }] }
      } },
      capabilities: () => ({ concurrencySafe: false, interruptBehavior: 'block' }),
      toolExecutor: { execute: async () => {
        toolStarted()
        await Bun.sleep(100)
        finished = true
        return 'written'
      } },
    },
    controller.signal,
  ))
  await started
  controller.abort()
  await turn
  expect(finished).toBe(true)
})
