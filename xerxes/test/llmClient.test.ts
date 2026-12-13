// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createHash } from 'node:crypto'

import { ProviderError, StreamTruncatedError } from '../src/core/errors.js'
import {
  collectLlmCompletion,
  completeLlm,
  CompletionDeadlineError,
  OpenAiCompatibleClient,
  type CompletionRequest,
  type FetchImplementation,
  type LlmClient,
  type LlmDelta,
} from '../src/llms/client.js'
import { reportedModelCapability } from '../src/llms/modelsDev.js'
import { classifyError } from '../src/runtime/errorClassifier.js'
import type { ToolCall, ToolDefinition } from '../src/types/toolCalls.js'
import { sseResponse } from './support/mockProvider.js'

const REQ: CompletionRequest = { model: 'gpt-4o', messages: [{ role: 'user', content: 'hi' }] }
const openAiClient = (fetchImplementation: FetchImplementation) =>
  new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'test-key', baseUrl: 'https://api.openai.com/v1', fetchImplementation })
const sseEvents = (chunks: readonly Record<string, unknown>[]) =>
  sseResponse([...chunks.map(c => `data: ${JSON.stringify(c)}\n\n`), 'data: [DONE]\n\n'])

async function collect(stream: AsyncIterable<unknown>): Promise<unknown[]> {
  const events: unknown[] = []
  for await (const e of stream) events.push(e)
  return events
}

function hungClient(observed: { signal?: AbortSignal | undefined }): LlmClient {
  return {
    stream() { throw new Error('unused by these tests') },
    complete: (_request, signal) => { observed.signal = signal; return new Promise(() => {}) },
  }
}

test('collectLlmCompletion keeps identical id-less tool calls instead of collapsing them', async () => {
  const repeated: ToolCall = { id: 'deterministic-call-id', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }
  async function* stream(): AsyncGenerator<LlmDelta> { yield { toolCalls: [repeated, repeated] }; yield { content: 'done', finishReason: 'tool_calls' } }
  const completion = await collectLlmCompletion(stream())
  expect(completion.toolCalls).toHaveLength(2)
  expect(completion.toolCalls[0]).toEqual(repeated)
  expect(completion.toolCalls[1]).toEqual(repeated)
  expect(completion.content).toBe('done')
})

test('index-less tool deltas carrying a new id or name start a new call instead of merging', async () => {
  const client = openAiClient(async () => sseEvents([
    { choices: [{ delta: { tool_calls: [{ id: 'call-1', function: { name: 'ReadFile', arguments: '{"path":"a.md"}' } }] } }] },
    { choices: [{ delta: { tool_calls: [{ id: 'call-2', function: { name: 'WriteFile', arguments: '{"path":"b.md"}' } }] } }] },
    { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
  ]))
  const toolCalls = (await collect(client.stream(REQ)) as { toolCalls?: readonly ToolCall[] }[]).flatMap(e => e.toolCalls ?? [])
  expect(toolCalls).toEqual([
    { id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'a.md' } } },
    { id: 'call-2', type: 'function', function: { name: 'WriteFile', arguments: { path: 'b.md' } } },
  ])
})

test('index-less continuation deltas without id or name still append to the current call', async () => {
  const client = openAiClient(async () => sseEvents([
    { choices: [{ delta: { tool_calls: [{ id: 'call-1', function: { name: 'ReadFile', arguments: '{"path"' } }] } }] },
    { choices: [{ delta: { tool_calls: [{ function: { arguments: ':"a.md"}' } }] } }] },
    { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
  ]))
  const toolCalls = (await collect(client.stream(REQ)) as { toolCalls?: readonly ToolCall[] }[]).flatMap(e => e.toolCalls ?? [])
  expect(toolCalls).toEqual([{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'a.md' } } }])
})

test('Kimi chat-completions aliases invalid names consistently and restores completed and streamed calls', async () => {
  const dottedName = 'mcp.tools/search'
  const reservedAlias = 'xerxes_' + createHash('sha256').update(dottedName).digest('hex').slice(0, 48)
  const names = [dottedName, 'mcp_tools_search', 'tool with spaces', '工具', '_private', '1tool', '-tool', 'x'.repeat(65), 'Valid-tool_2', reservedAlias]
  const historyOnly = 'retired.tool', resultOnly = 'result.only'
  const tools: ToolDefinition[] = names.map(name => ({ type: 'function', function: { name, description: 'tool', parameters: { type: 'object', properties: {} } } }))
  const input: CompletionRequest = {
    model: 'kimi-for-coding', tools,
    messages: [
      { role: 'assistant', content: '', tool_calls: [{ id: 'previous', type: 'function', function: { name: dottedName, arguments: {} } }, { id: 'retired', type: 'function', function: { name: historyOnly, arguments: {} } }] },
      { role: 'tool', name: dottedName, tool_call_id: 'previous', content: 'done' },
      { role: 'tool', name: resultOnly, tool_call_id: 'retired', content: 'done' },
    ],
  }
  const before = JSON.stringify(input)
  for (const providerName of ['kimi', 'kimi-code', 'moonshotai', 'moonshotai-cn'] as const) {
    for (const op of ['complete', 'stream', 'stream-done'] as const) {
      let previousNames: (string | undefined)[] | undefined
      const client = new OpenAiCompatibleClient({
        providerName, apiKey: 'test', baseUrl: 'https://example.invalid/v1',
        fetchImplementation: async (_url, init) => {
          const payload = JSON.parse(String(init?.body)) as { tools: { function: { name: string } }[]; messages: { name?: string; tool_calls?: { function: { name: string } }[] }[] }
          const wireNames = payload.tools.map(t => t.function.name)
          expect(new Set(wireNames).size).toBe(names.length)
          for (const n of wireNames) expect(n).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/)
          for (const [i, n] of names.entries()) if (/^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/.test(n)) expect(wireNames[i]).toBe(n)
          expect(wireNames[0]).not.toBe(reservedAlias)
          expect(payload.messages[0]?.tool_calls?.[0]?.function.name).toBe(wireNames[0])
          expect(payload.messages[1]?.name).toBe(wireNames[0])
          const retired = payload.messages[0]?.tool_calls?.[1]?.function.name
          const result = payload.messages[2]?.name
          expect(retired).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/)
          expect(result).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/)
          const allNames = [...wireNames, retired, result]
          expect(new Set(allNames).size).toBe(names.length + 2)
          if (previousNames) expect(allNames).toEqual(previousNames)
          previousNames = allNames
          const calls = [wireNames[0], retired, result, 'Valid-tool_2'].map((name, index) => ({ index, id: `call-${index}`, type: 'function', function: { name, arguments: '{}' } }))
          return op === 'complete'
            ? Response.json({ choices: [{ message: { content: '', tool_calls: calls }, finish_reason: 'tool_calls' }] })
            : sseEvents([
              { choices: [{ delta: { tool_calls: calls.map(c => ({ ...c, function: { ...c.function, arguments: '{' } })) } }] },
              { choices: [{ delta: { tool_calls: calls.map(c => ({ index: c.index, function: { arguments: '}' } })) } }] },
              ...(op === 'stream' ? [{ choices: [{ delta: {}, finish_reason: 'tool_calls' }] }] : []),
            ])
        },
      })
      for (let retry = 0; retry < 2; retry += 1) {
        const completion = op === 'complete' ? await client.complete(input) : await collectLlmCompletion(client.stream(input))
        expect(completion.toolCalls.map(c => c.function.name)).toEqual([dottedName, historyOnly, resultOnly, 'Valid-tool_2'])
      }
    }
  }
  expect(JSON.stringify(input)).toBe(before)
})

test('non-Kimi chat-completions leaves tool names unchanged', async () => {
  const name = 'mcp.tools/search'
  const client = openAiClient(async (_url, init) => {
    const payload = JSON.parse(String(init?.body)) as { tools: { function: { name: string } }[]; messages: { name?: string; tool_calls?: { function: { name: string } }[] }[] }
    expect(payload.tools[0]?.function.name).toBe(name)
    expect(payload.messages[0]?.tool_calls?.[0]?.function.name).toBe(name)
    expect(payload.messages[1]?.name).toBe(name)
    return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })
  })
  await client.complete({
    ...REQ,
    tools: [{ type: 'function', function: { name, description: 'tool', parameters: {} } }],
    messages: [{ role: 'assistant', content: '', tool_calls: [{ id: 'old', type: 'function', function: { name, arguments: {} } }] }, { role: 'tool', tool_call_id: 'old', name, content: 'ok' }],
  })
})

test('Kimi usage keeps cache reads, writes and uncached input disjoint without masking top-level reads', async () => {
  const usage = { prompt_tokens: 1_000, completion_tokens: 20, cached_tokens: 700, prompt_tokens_details: { cached_tokens: 0, cache_write_tokens: 100 } }
  for (const op of ['complete', 'stream'] as const) {
    const client = new OpenAiCompatibleClient({
      providerName: 'kimi-code', apiKey: 'test', baseUrl: 'https://example.invalid/v1',
      fetchImplementation: async () => op === 'complete'
        ? Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }], usage })
        : sseEvents([{ choices: [{ delta: { content: 'ok' }, finish_reason: 'stop' }] }, { choices: [], usage }]),
    })
    const completion = op === 'complete' ? await client.complete(REQ) : await collectLlmCompletion(client.stream(REQ))
    expect(completion.usage).toEqual({ inputTokens: 200, outputTokens: 20, cacheReadTokens: 700, cacheCreationTokens: 100 })
  }
})

test('chat-completions usage reports cached prompt tokens apart from fresh input tokens', async () => {
  const usage = { prompt_tokens: 20, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 12 }, completion_tokens_details: { reasoning_tokens: 3 } }
  const expected = { inputTokens: 8, outputTokens: 5, cacheReadTokens: 12, reasoningTokens: 3 }
  expect(await collect(openAiClient(async () => sseEvents([{ choices: [{ delta: { content: 'hi' } }] }, { choices: [{ delta: {}, finish_reason: 'stop' }], usage }])).stream(REQ)))
    .toContainEqual({ finishReason: 'stop', usage: expected })
  expect((await openAiClient(async () => Response.json({ choices: [{ finish_reason: 'stop', message: { content: 'hi' } }], usage })).complete(REQ)).usage).toEqual(expected)
})

test('chat-completions normalizes GLM cache-hit usage fields', async () => {
  const usage = { prompt_tokens: 10_000, completion_tokens: 50, prompt_cache_hit_tokens: 9_700, prompt_cache_miss_tokens: 300 }
  const expected = { inputTokens: 300, outputTokens: 50, cacheReadTokens: 9_700 }
  expect(await collect(openAiClient(async () => sseEvents([{ choices: [{ delta: { content: 'hi' } }] }, { choices: [{ delta: {}, finish_reason: 'stop' }], usage }])).stream(REQ)))
    .toContainEqual({ finishReason: 'stop', usage: expected })
  expect((await openAiClient(async () => Response.json({ choices: [{ finish_reason: 'stop', message: { content: 'hi' } }], usage })).complete(REQ)).usage).toEqual(expected)
})

test('chat-completions mirrors Pi cache placement and cache-write accounting', async () => {
  const client = openAiClient(async () => Response.json({
    choices: [{ finish_reason: 'stop', message: { content: 'done' } }],
    usage: { prompt_tokens: 1_000, completion_tokens: 20, cached_tokens: 700, prompt_tokens_details: { cache_write_tokens: 100 } },
  }))
  expect((await client.complete(REQ)).usage).toEqual({ inputTokens: 200, outputTokens: 20, cacheReadTokens: 700, cacheCreationTokens: 100 })
})

test('streamed usage whose cache split arrives in a later frame is not double counted', async () => {
  const client = openAiClient(async () => sseEvents([
    { choices: [{ delta: { content: 'hi' } }], usage: { prompt_tokens: 1_000, completion_tokens: 1 } },
    { choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 1_000, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 700 } } },
  ]))
  const usages = (await collect(client.stream(REQ))).flatMap(d => (d as { usage?: unknown }).usage ? [(d as { usage: unknown }).usage] : [])
  expect(usages.at(-1)).toMatchObject({ inputTokens: 300, cacheReadTokens: 700, outputTokens: 5 })
})

test('chat-completions propagates Retry-After delta-seconds as structured classifier metadata', async () => {
  for (const op of ['complete', 'stream'] as const) {
    const client = openAiClient(async () => new Response('slow down', { status: 429, headers: { 'Retry-After': '2.5' } }))
    const failure = await (op === 'complete' ? client.complete(REQ) : collect(client.stream(REQ))).catch(e => e as unknown)
    expect(failure).toBeInstanceOf(ProviderError)
    expect((failure as ProviderError).details).toMatchObject({ status: 429, retryAfterSeconds: 2.5 })
    expect(classifyError(failure)).toMatchObject({ kind: 'rate_limit', retryable: true, suggestedBackoffSeconds: 2.5 })
  }
})

test('an OpenAI-compatible 429 prefers retry-after-ms over retry-after', async () => {
  const f1 = await openAiClient(async () => new Response('{"error":{"message":"Rate limit reached"}}', { status: 429, headers: { 'retry-after-ms': '1500', 'retry-after': '9' } }))
    .complete({ model: 'retry-ms-probe', messages: [{ role: 'user', content: 'hi' }] }).catch(e => e as unknown)
  expect(classifyError(f1)).toMatchObject({ kind: 'rate_limit', suggestedBackoffSeconds: 1.5 })
  const f2 = await openAiClient(async () => new Response('{"error":{"message":"Rate limit reached"}}', { status: 429, headers: { 'retry-after': '9' } }))
    .complete({ model: 'retry-s-probe', messages: [{ role: 'user', content: 'hi' }] }).catch(e => e as unknown)
  expect(classifyError(f2).suggestedBackoffSeconds).toBe(9)
})

test('a size refusal that states the window is an overflow and records that window for the model', async () => {
  const refusal = JSON.stringify({ error: { message: 'Invalid request: Your request exceeded model token limit: 1048576 (requested: 1232443)', type: 'invalid_request_error' } })
  for (const op of ['complete', 'stream'] as const) {
    const model = `window-probe-${op}`
    const client = openAiClient(async () => new Response(refusal, { status: 400 }))
    const input: CompletionRequest = { model, messages: [{ role: 'user', content: 'hi' }] }
    const failure = await (op === 'complete' ? client.complete(input) : collect(client.stream(input))).catch(e => e as unknown)
    expect(failure).toBeInstanceOf(ProviderError)
    expect(classifyError(failure)).toMatchObject({ kind: 'context_overflow' })
    expect(reportedModelCapability('openai', model)?.contextLimit).toBe(1_048_576)
  }
  await openAiClient(async () => new Response('{"error":{"message":"max_tokens must be at most 32768"}}', { status: 400 }))
    .complete({ model: 'window-probe-plain', messages: [{ role: 'user', content: 'hi' }] }).catch(() => undefined)
  expect(reportedModelCapability('openai', 'window-probe-plain')).toBeUndefined()
})

test('chat-completions parses Retry-After HTTP dates and ignores malformed values', async () => {
  const retryAt = new Date(Date.now() + 30_000).toUTCString()
  const datedFailure = await openAiClient(async () => new Response('unavailable', { status: 503, headers: { 'Retry-After': retryAt } }))
    .complete(REQ).then(() => { throw new Error('expected request to fail') }, e => e as ProviderError)
  expect(datedFailure.details.status).toBe(503)
  const datedBackoff = classifyError(datedFailure).suggestedBackoffSeconds
  expect(datedBackoff).toBeGreaterThanOrEqual(28)
  expect(datedBackoff).toBeLessThanOrEqual(30)

  const malformedFailure = await collect(openAiClient(async () => new Response('slow down', { status: 429, headers: { 'Retry-After': 'next Tuesday-ish' } })).stream(REQ))
    .then(() => { throw new Error('expected request to fail') }, e => e as ProviderError)
  expect(malformedFailure.details).toEqual({ status: 429 })
  expect(classifyError(malformedFailure).suggestedBackoffSeconds).toBeUndefined()
})

test('chat-completions SSE requires an explicit terminal finish event', async () => {
  const client = openAiClient(async () => sseResponse(['data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']))
  await expect(collect(client.stream(REQ))).rejects.toThrow('stream ended before a terminal completion event')
})

test('a stream cut short before its terminal event is a retryable transport fault', async () => {
  const client = openAiClient(async () => sseResponse(['data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']))
  const failure = await collect(client.stream(REQ)).then(() => undefined, (e: unknown) => e)
  expect(failure).toBeInstanceOf(StreamTruncatedError)
  expect(classifyError(failure)).toMatchObject({ kind: 'transient', retryable: true })
  expect(classifyError(new Error((failure as Error).message)).retryable).toBe(true)
})

test('documented provider finish reasons map onto the neutral vocabulary instead of failing the reply', async () => {
  const finishWith = (reason: string) => openAiClient(async () => sseEvents([
    { choices: [{ delta: { content: 'Hello' } }] },
    { choices: [{ delta: { content: ' world' }, finish_reason: reason }] },
  ]))
  expect(await collect(finishWith('eos').stream(REQ))).toEqual([{ content: 'Hello' }, { content: ' world', finishReason: 'stop' }])
  expect(await collect(finishWith('model_context_window_exceeded').stream(REQ))).toContainEqual({ content: ' world', finishReason: 'length' })
  for (const reason of ['insufficient_system_resource', 'network_error']) {
    const failure = await collect(finishWith(reason).stream(REQ)).then(() => undefined, (e: unknown) => e)
    expect(classifyError(failure).retryable).toBe(true)
    expect(classifyError(new Error((failure as Error).message)).retryable).toBe(true)
  }
  await expect(collect(finishWith('content_filter').stream(REQ))).rejects.toThrow('provider finish_reason: content_filter')
})

test('completeLlm enforces its deadline even when the client ignores the abort signal', async () => {
  const observed: { signal?: AbortSignal } = {}
  const started = Date.now()
  await expect(completeLlm(hungClient(observed), REQ, undefined, { timeoutMs: 25 })).rejects.toBeInstanceOf(CompletionDeadlineError)
  expect(Date.now() - started).toBeLessThan(2_000)
  expect(observed.signal?.aborted).toBeTrue()
})

test('completeLlm applies the same deadline when collecting a stream-only client', async () => {
  const client: LlmClient = { stream: async function* (): AsyncGenerator<LlmDelta> { await new Promise<never>(() => {}); yield {} } }
  const failure = await completeLlm(client, REQ, undefined, { timeoutMs: 25 }).then(() => { throw new Error('expected deadline rejection') }, e => e)
  expect(failure).toBeInstanceOf(CompletionDeadlineError)
  expect((failure as CompletionDeadlineError).timeoutMs).toBe(25)
})

test('a caller abort is honored immediately and independently of the deadline', async () => {
  const controller = new AbortController()
  const observed: { signal?: AbortSignal } = {}
  const pending = completeLlm(hungClient(observed), REQ, controller.signal, { timeoutMs: 60_000 })
  controller.abort()
  const reason = await pending.then(() => { throw new Error('expected the call to reject') }, e => e)
  expect((reason as Error).name).toBe('AbortError')
  expect(observed.signal?.aborted).toBeTrue()
})
