// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { ConfigurationError, ProviderError, StreamTruncatedError } from '../src/core/errors.js'
import { ModelCallBudget, withModelCallBudget } from '../src/llms/callBudget.js'
import { OpenAiCompatibleClient, ResponsesApiClient, type LlmDelta } from '../src/llms/client.js'
import { MODEL_REFUSAL_CODE } from '../src/runtime/errorClassifier.js'
import { DataBoundaryError } from '../src/security/boundaryTypes.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { EMPTY_REPLY_NUDGE, runTurn, type TurnDependencies, type TurnRequest } from '../src/streaming/loop.js'
import type { ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const write: ToolDefinition = { type: 'function', function: { name: 'WriteFile', description: 'write', parameters: { type: 'object' } } }
const call = (id: string): ToolCall => ({ type: 'function', id, function: { name: 'WriteFile', arguments: { file_path: 'test.txt', content: 'hello' } } })
const usage = { inputTokens: 10, outputTokens: 2 }
const tlsMessage = 'The TLS handshake failed. Does the server speak TLS on this port?'

async function run(deps: TurnDependencies, options: Partial<TurnRequest> = {}, signal?: AbortSignal) {
  const state = createAgentState(), events: StreamEvent[] = [], delays: number[] = []
  const stream = runTurn({ model: 'gpt-4o', state, userMessage: 'do the work', permissionMode: 'accept-all', tools: [write], ...options }, {
    persistentRetries: true, delay: async ms => { delays.push(ms) }, ...deps,
  }, signal)
  for await (const event of stream) events.push(event)
  return { state, events, delays, retries: events.filter(e => e.type === 'provider_retry') }
}

test('a silent first completion and long thinking-only streak retry with one request-only nudge and accurate usage', async () => {
  const prompts: string[] = []
  const { state, events, retries, delays } = await run({ llm: { async *stream(request) {
    prompts.push(JSON.stringify(request.messages))
    if (prompts.length > 40) yield { content: 'Recovered', usage }
    else if (prompts.length === 1) yield { finishReason: 'stop', usage }
    else if (prompts.length % 2) yield { content: ' \n', usage }
    else yield { thinking: 'not an answer', usage }
  } } })
  expect(prompts).toHaveLength(41)
  expect(prompts[1]).toContain(EMPTY_REPLY_NUDGE)
  expect(new Set(prompts.slice(1)).size).toBe(1)
  expect(delays.slice(0, 7)).toEqual([1000, 2000, 4000, 8000, 16000, 30000, 30000])
  expect(delays.at(-1)).toBe(30000)
  expect(retries.at(-1)).toMatchObject({ cause: 'empty_reply', attempt: 40, final: false, maxAttempts: 0 })
  expect(state.messages.map(m => m.content)).toEqual(['do the work', 'Recovered'])
  expect(state.thinkingContent).toEqual([''])
  expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed', apiCallsCount: 41, usage: { inputTokens: 410, outputTokens: 82 } })
})

test('empty and cut-off streams after a write do not restart the turn, duplicate a prefix or execute partial calls', async () => {
  const executions: string[] = [], prompts: string[] = []
  const { state, events, retries } = await run({
    llm: { async *stream(request) {
      prompts.push(JSON.stringify(request.messages))
      if (prompts.length === 1) { yield { toolCalls: [call('committed')] }; return }
      if (prompts.length < 6) return
      if (prompts.length < 14) {
        yield { content: 'Here is the result', toolCalls: [call('cut-off')] }
        throw new StreamTruncatedError('provider', 'stream ended before sentinel-secret')
      }
      yield { content: 'Here is the result: done.' }
    } },
    toolExecutor: { async execute(tool) { executions.push(tool.id); return 'saved once' } },
  })
  expect(executions).toEqual(['committed'])
  expect(prompts).toHaveLength(14)
  expect(prompts.slice(1).every(p => p.includes('saved once') && !p.includes('cut-off'))).toBe(true)
  expect(events.filter(e => e.type === 'text').map(e => e.text).join('')).toBe('Here is the result: done.')
  expect(retries.at(-1)).toMatchObject({ cause: 'interrupted', attempt: 12, final: false })
  expect(JSON.stringify(retries)).not.toContain('sentinel-secret')
  expect(state.messages.map(m => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant'])
  expect(state.messages.at(-1)?.content).toBe('Here is the result: done.')
  expect(events.at(-1)).toMatchObject({ reason: 'completed', toolCallsCount: 1, apiCallsCount: 14 })
})

test('network, overload, timeout and temporary rate limit recover beyond the old limits; useful work resets backoff', async () => {
  let calls = 0
  const { retries, events, delays } = await run({
    llm: { async *stream() {
      calls++
      if (calls <= 10) throw new TypeError('fetch failed')
      if (calls <= 16) throw new Error('HTTP 503 overloaded')
      if (calls === 17) { yield { toolCalls: [call('write')] }; return }
      if (calls === 18) throw new Error('HTTP 429 too many requests; retry-after: 13s')
      if (calls === 19) throw new Error('request timeout')
      yield { content: 'Saved' }
    } }, toolExecutor: { async execute() { return 'saved' } },
  })
  expect(calls).toBe(20)
  expect(retries[9]).toMatchObject({ cause: 'connection', attempt: 10 })
  expect(retries[15]).toMatchObject({ cause: 'unavailable', attempt: 16 })
  expect(retries[16]).toMatchObject({ cause: 'rate_limit', attempt: 1, delay: 13000 })
  expect(retries[17]).toMatchObject({ cause: 'timeout', attempt: 2 })
  expect(delays.every(ms => ms > 0 && ms <= 30000)).toBe(true)
  expect(events.at(-1)).toMatchObject({ reason: 'completed', toolCallsCount: 1 })
})

test('TLS handshake failures retry only the pending provider request after a write, beyond the network limit', async () => {
  const executions: string[] = [], requests: string[] = []
  const llm = new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'fixture', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_input, init) => {
      requests.push(String(init?.body))
      if (requests.length === 1) {
        const tool = { index: 0, id: 'committed', type: 'function', function: { name: 'WriteFile', arguments: '{"file_path":"test.txt","content":"hello"}' } }
        const frame = { choices: [{ delta: { tool_calls: [tool] }, finish_reason: 'tool_calls' }] }
        return new Response(`data: ${JSON.stringify(frame)}\n\ndata: [DONE]\n\n`)
      }
      if (requests.length === 2) throw Object.assign(new TypeError(`EPROTO: ${tlsMessage}`), { code: 'EPROTO' })
      if (requests.length === 3) throw new ProviderError('fixture', 'request failed', { code: 'EPROTO' })
      if (requests.length === 4) throw new Error(tlsMessage)
      if (requests.length < 10) throw new ProviderError('fixture', `EPROTO: ${tlsMessage}`)
      return new Response('data: {"choices":[{"delta":{"content":"Saved"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
    } })
  const { events, retries, delays, state } = await run({ llm,
    toolExecutor: { async execute(tool) { executions.push(tool.id); return 'saved once' } },
  })
  expect(events.at(-1)).toMatchObject({ reason: 'completed', apiCallsCount: 10, toolCallsCount: 1 })
  expect(executions).toEqual(['committed'])
  expect(requests.slice(1).every(body => body.includes('saved once'))).toBe(true)
  expect(state.messages.map(m => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant'])
  expect(delays).toEqual([1000, 2000, 4000, 8000, 16000, 30000, 30000, 30000])
  expect(retries).toHaveLength(8)
  expect(retries.every(e => !e.final && e.cause === 'connection' && e.error === 'Connection lost')).toBe(true)
})

test('a successful HTTP status with no stream body is an interruption, not a fatal rejection', async () => {
  let calls = 0
  const llm = new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'fixture', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async () => ++calls === 1 ? new Response(null, { status: 204 })
      : new Response('data: {"choices":[{"delta":{"content":"Recovered"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n') })
  const { events, retries } = await run({ llm })
  expect(retries).toMatchObject([{ cause: 'interrupted', final: false }])
  expect(events.at(-1)).toMatchObject({ reason: 'completed', apiCallsCount: 2 })
})

test('a zero-byte 200 retries without treating a misconfigured HTML endpoint as an endless outage', async () => {
  for (const body of ['', '<html>Sign in</html>']) {
    let calls = 0
    const llm = new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'fixture', baseUrl: 'https://example.invalid/v1',
      fetchImplementation: async () => ++calls === 1 ? new Response(body)
        : new Response('data: {"choices":[{"delta":{"content":"Recovered"},"finish_reason":"stop"}]}\n\n') })
    const { events, retries } = await run({ llm })
    expect(retries).toMatchObject([body ? { final: true } : { cause: 'interrupted', final: false }])
    expect(events.at(-1)).toMatchObject(body ? { reason: 'provider_failed', apiCallsCount: 1 } : { reason: 'completed', apiCallsCount: 2 })
  }
})

test.each(['chat', 'responses'])('a stalled %s SSE reader is cancelled before retry, even if fetch ignores the signal', async api => {
  let requests = 0, cancelled = false, cancelledBeforeRetry = false
  const frame = api === 'chat' ? { choices: [{ delta: { content: 'Result' } }] } : { type: 'response.output_text.delta', delta: 'Result' }
  const done = api === 'chat' ? '[DONE]' : JSON.stringify({ type: 'response.completed', response: { status: 'completed' } })
  const data = `data: ${JSON.stringify(frame)}\n\n`
  const Client = api === 'chat' ? OpenAiCompatibleClient : ResponsesApiClient
  const llm = new Client({ providerName: 'openai', apiKey: 'fixture', baseUrl: 'https://example.invalid/v1', fetchImplementation: async () => {
    if (++requests === 1) return new Response(new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(new TextEncoder().encode(data)) },
      cancel() { cancelled = true },
    }))
    cancelledBeforeRetry = cancelled
    return new Response(`${data}data: ${done}\n\n`)
  } })
  const { events, retries } = await run({ llm, streamInactivityTimeoutMs: 30 })
  expect(retries).toMatchObject([{ cause: 'timeout', final: false }])
  expect(cancelledBeforeRetry).toBe(true)
  expect(events.at(-1)).toMatchObject({ reason: 'completed', apiCallsCount: 2 })
})

test.each(['provider', 'stop'] as const)('a transport AbortError only cancels the turn on an actual Stop: %s', async origin => {
  const stop = new AbortController()
  let calls = 0
  const { events, retries } = await run({ llm: { async *stream() {
    if (++calls === 1) {
      yield { content: 'First part' }
      if (origin === 'stop') stop.abort()
      throw new DOMException('The operation was aborted', 'AbortError')
    }
    yield { content: 'First part and the rest' }
  } } }, {}, stop.signal)
  if (origin === 'stop') {
    expect(retries).toHaveLength(0)
    expect(events.at(-1)).toMatchObject({ reason: 'aborted', apiCallsCount: 1 })
  } else {
    expect(retries).toMatchObject([{ cause: 'interrupted', final: false }])
    expect(events.filter(e => e.type === 'text').map(e => e.text).join('')).toBe('First part and the rest')
    expect(events.at(-1)).toMatchObject({ reason: 'completed', apiCallsCount: 2 })
  }
})

test.each(['empty', 'network'])('a steer wakes %s backoff and reaches the very next request', async stage => {
  let wake = new AbortController(), interrupted = false
  const prompts: string[] = []
  const { events } = await run({
    llm: { async *stream(request) {
      prompts.push(JSON.stringify(request.messages))
      if (prompts.length > 1) yield { content: 'Got it' }
      else if (stage === 'network') throw new TypeError('fetch failed')
    } },
    steerWake: () => wake.signal,
    drainSteer: () => {
      if (!wake.signal.aborted) return []
      wake = new AbortController()
      return ['change direction']
    },
    delay: async (_delay, signal) => {
      wake.abort(new Error('Steer received'))
      interrupted = signal?.aborted === true
      signal?.throwIfAborted()
    },
  })
  expect(interrupted).toBeTrue()
  expect(prompts[1]).toContain('change direction')
  expect(events.at(-1)).toMatchObject({ reason: 'completed', apiCallsCount: 2 })
})

test('a stalled request is aborted by the watchdog and the replacement can finish', async () => {
  let calls = 0, timedOut = false
  const { events, retries } = await run({ streamInactivityTimeoutMs: 15, llm: { async *stream(_request, signal) {
    if (++calls === 1) {
      yield { thinking: 'started' }
      await new Promise<void>(resolve => signal?.addEventListener('abort', () => { timedOut = true; resolve() }, { once: true }))
    } else yield { content: 'Recovered' }
  } } })
  expect(timedOut).toBe(true)
  expect(retries[0]).toMatchObject({ cause: 'timeout', final: false })
  expect(events.at(-1)).toMatchObject({ reason: 'completed', apiCallsCount: 2 })
})

for (const stage of ['empty', 'network']) test(`Stop during ${stage} backoff is immediate and not a provider failure`, async () => {
  let calls = 0
  const stop = new AbortController()
  const { events, retries } = await run({
    llm: { async *stream(): AsyncGenerator<LlmDelta> { calls++; if (stage === 'network') throw new TypeError('fetch failed') } },
    delay: async (_delay, signal) => { stop.abort(new Error('Stopped')); signal?.throwIfAborted() },
  }, {}, stop.signal)
  expect(calls).toBe(1)
  expect(retries).toHaveLength(1)
  expect(retries[0]?.final).toBe(false)
  expect(events.filter(e => e.type === 'turn_done')).toMatchObject([{ reason: 'aborted' }])
  expect(events.some(e => e.type === 'text')).toBe(false)
})

test('an explicit network cap and model call budget still stop the current request', async () => {
  const capped = await run({ maxNetworkRetries: 1, llm: { async *stream(): AsyncGenerator<LlmDelta> { throw new TypeError('fetch failed') } } })
  expect(capped.events.at(-1)).toMatchObject({ reason: 'provider_failed', apiCallsCount: 2 })
  const budget = new ModelCallBudget(2)
  const { events } = await withModelCallBudget(budget, () => run({ llm: { async *stream() { yield { finishReason: 'stop', usage } } } }))
  expect(budget.usage).toMatchObject({ settled_calls: 2, input_tokens: 20, output_tokens: 4 })
  expect(events.at(-1)).toMatchObject({ reason: 'provider_failed', apiCallsCount: 2 })
})

test('a provider filter or non-retryable error never becomes an empty-reply loop', async () => {
  for (const failure of [
    new Error('401 invalid API key'), new Error('400 invalid request'), new Error('429 insufficient_quota'),
    new ConfigurationError('base_url', tlsMessage), new ProviderError('fixture', tlsMessage, { code: 'EPROTO' }, { status: 401 }),
    Object.assign(new Error('declined'), { code: MODEL_REFUSAL_CODE }), new Error('context window exceeded'),
    new DataBoundaryError('DATA_BOUNDARY_DENIED', 'Cloud temporarily denied'), new Error('unknown error'),
  ]) {
    let calls = 0
    const { delays, events } = await run({ llm: { async *stream() { if (++calls < 3) throw failure; yield { content: 'unexpected' } } } })
    expect(delays).toEqual([])
    expect(events.at(-1)).toMatchObject({ reason: expect.stringMatching(/provider_failed|context_overflow/), apiCallsCount: 1 })
  }
  let calls = 0
  const { events } = await run({ llm: { async *stream() {
    if (++calls < 3) yield { thinking: 'private', finishReason: 'content_filter' }
    else yield { content: 'unexpected' }
  } } })
  expect(events.at(-1)).toMatchObject({ reason: 'turn_failed', apiCallsCount: 1 })
  expect(events.some(e => e.type === 'provider_retry' && e.final && /filter/i.test(e.error))).toBe(true)
})

test('a declined attempt leaves nothing in the saved answer, runs no tools, and names the model that took over', async () => {
  const executions: string[] = []
  const { state, events, retries, delays } = await run({
    llm: { async *stream() {
      yield { thinking: 'abandoned idea' }
      yield { content: 'Half an ans', toolCalls: [call('abandoned')] }
      yield { declined: { category: 'frontier_llm', explanation: 'Blocked by the safety classifiers.' } }
      yield { answeredBy: 'claude-opus-5-5' }
      yield { content: 'The task is idle.' }
      yield { finishReason: 'stop', usage }
    } },
    toolExecutor: { async execute(tool) { executions.push(tool.id); return 'ran' } },
  })
  expect(executions).toEqual([])
  expect(state.messages.map(m => m.content)).toEqual(['do the work', 'The task is idle.'])
  expect(JSON.stringify(state)).not.toContain('abandoned')
  expect(retries).toHaveLength(1)
  expect(retries[0]).toMatchObject({ final: false, error: expect.stringContaining('claude-opus-5-5') })
  expect(delays).toEqual([])
  expect(events.at(-1)).toMatchObject({ reason: 'completed', toolCallsCount: 0, apiCallsCount: 1 })
})

test('a request that stays declined ends the turn with the reason given and is not sent again', async () => {
  let calls = 0
  const { state, events, retries } = await run({ llm: { async *stream() {
    calls += 1
    yield { content: 'Half' }
    yield { declined: {} }
    yield { finishReason: 'refusal', declined: { explanation: 'Blocked by the safety classifiers.' } }
  } } })
  expect(calls).toBe(1)
  expect(retries).toMatchObject([{ final: true, error: expect.stringContaining('Blocked by the safety classifiers.') }])
  expect(state.messages.map(m => m.content)).not.toContain('Half')
  expect(events.at(-1)).toMatchObject({ reason: 'turn_failed', apiCallsCount: 1 })
})

test('a bounded caller still terminates with a reason when the model gives no answer', async () => {
  const { events, retries } = await run({ persistentRetries: false, llm: { async *stream() { yield { content: '' } } } })
  expect(retries.at(-1)).toMatchObject({ final: true, cause: 'empty_reply', error: expect.stringMatching(/no (visible )?(answer|text)/i) })
  expect(events.at(-1)).toMatchObject({ reason: 'turn_failed', apiCallsCount: 1 })
})
