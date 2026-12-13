// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ProviderError } from '../src/core/errors.js'
import { createLlmClient, type CompletionRequest, type FetchImplementation } from '../src/llms/client.js'
import { GEMINI_SKIP_SIGNATURE, GeminiClient, messagesToGemini } from '../src/llms/gemini.js'
import { classifyError } from '../src/runtime/errorClassifier.js'

const READ_FILE = {
  type: 'function' as const,
  function: { name: 'ReadFile', description: 'Read one file.', parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] } },
}
const REQ: CompletionRequest = { model: 'gemini-2.0-flash', messages: [{ role: 'user', content: 'hello' }] }
const mkClient = (fetchImplementation: FetchImplementation, extra: Partial<ConstructorParameters<typeof GeminiClient>[0]> = {}) =>
  new GeminiClient({ apiKey: 'test-key', fetchImplementation, ...extra })

async function collect(stream: AsyncIterable<unknown>): Promise<unknown[]> {
  const events: unknown[] = []
  for await (const e of stream) events.push(e)
  return events
}

function textSseResponse(text: string, chunkSizes: readonly number[] = []): Response {
  const bytes = new TextEncoder().encode(text)
  return new Response(new ReadableStream({
    start(c) {
      let off = 0, i = 0
      while (off < bytes.byteLength) { const sz = chunkSizes[i++] ?? bytes.byteLength; c.enqueue(bytes.slice(off, off + sz)); off += sz }
      c.close()
    },
  }), { headers: { 'Content-Type': 'text/event-stream' } })
}
const sseEvents = (events: readonly Record<string, unknown>[], chunkSizes: readonly number[] = []) =>
  textSseResponse(`${events.map(e => `data: ${JSON.stringify(e)}\n\n`).join('')}data: [DONE]\n\n`, chunkSizes)

test('Gemini conversion separates system instructions and preserves native tool context', () => {
  expect(messagesToGemini([
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: [{ type: 'text', text: 'Inspect ' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,aGVsbG8=' } }, { type: 'image_url', image_url: { url: 'https://images.test/reference.png' } }] },
    { role: 'assistant', content: 'I will inspect it.', thinking: 'Need a source read.', thinking_signature: 'thought-1', tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }] },
    { role: 'tool', tool_call_id: 'call-1', content: '# Xerxes' },
    { role: 'tool', tool_call_id: 'call-2', name: 'RunTests', content: 'failed', is_error: true },
  ])).toEqual({
    systemInstruction: { parts: [{ text: 'Be concise.' }] },
    contents: [
      { role: 'user', parts: [{ text: 'Inspect ' }, { inlineData: { mimeType: 'image/png', data: 'aGVsbG8=' } }, { text: '[Image: https://images.test/reference.png]' }] },
      { role: 'model', parts: [{ text: 'Need a source read.', thought: true }, { text: 'I will inspect it.' }, { functionCall: { id: 'call-1', name: 'ReadFile', args: { path: 'README.md' } }, thoughtSignature: 'thought-1' }] },
      { role: 'user', parts: [{ functionResponse: { id: 'call-1', name: 'ReadFile', response: { output: '# Xerxes' } } }, { functionResponse: { id: 'call-2', name: 'RunTests', response: { error: 'failed' } } }] },
    ],
  })
})

test('Gemini direct REST stream sends native settings and normalizes all shared deltas', async () => {
  let endpoint: URL | undefined, payload: Record<string, unknown> | undefined, apiKey: string | undefined
  const client = mkClient(async (input, init) => {
    endpoint = new URL(String(input))
    payload = JSON.parse(String(init?.body)) as Record<string, unknown>
    apiKey = new Headers(init?.headers).get('x-goog-api-key') ?? undefined
    return sseEvents([
      { candidates: [{ content: { parts: [{ text: 'Hello ' }, { text: 'Inspect source.', thought: true, thoughtSignature: 'thought-2' }] } }] },
      {
        candidates: [{ content: { parts: [{ text: 'world' }, { functionCall: { id: 'gemini-call-1', name: 'ReadFile', args: { path: 'README.md' } } }] }, finishReason: 'STOP' }],
        usageMetadata: { promptTokenCount: 11, candidatesTokenCount: 7, cachedContentTokenCount: 3, thoughtsTokenCount: 2 },
      },
    ], [7, 13, 5])
  }, { baseUrl: 'https://gemini.test/v1beta', generationConfig: { responseMimeType: 'application/json', topK: 42 }, safetySettings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_ONLY_HIGH' }] })

  const events = await collect(client.stream({
    model: 'gemini/gemini-2.0-flash', messages: [{ role: 'system', content: 'Be concise.' }, { role: 'user', content: 'Read the README.' }],
    maxTokens: 99, temperature: 0.2, topK: 64, topP: 0.7, stop: ['<stop>'], tools: [READ_FILE], toolChoice: 'any',
  }))
  expect(endpoint?.toString()).toBe('https://gemini.test/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse')
  expect(apiKey).toBe('test-key')
  expect(payload).toEqual({
    systemInstruction: { parts: [{ text: 'Be concise.' }] },
    contents: [{ role: 'user', parts: [{ text: 'Read the README.' }] }],
    generationConfig: { responseMimeType: 'application/json', topK: 64, maxOutputTokens: 99, temperature: 0.2, topP: 0.7, stopSequences: ['<stop>'] },
    safetySettings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_ONLY_HIGH' }],
    tools: [{ functionDeclarations: [{ name: READ_FILE.function.name, description: READ_FILE.function.description, parametersJsonSchema: READ_FILE.function.parameters }] }],
    toolConfig: { functionCallingConfig: { mode: 'ANY' } },
  })
  expect(events).toContainEqual({ content: 'Hello ', thinking: 'Inspect source.', thinkingSignature: 'thought-2' })
  expect(events).toContainEqual({
    content: 'world', finishReason: 'stop',
    usage: { inputTokens: 8, outputTokens: 9, cacheReadTokens: 3, reasoningTokens: 2 },
    toolCalls: [{ id: 'gemini-call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }],
  })
})

test('Gemini usage treats cached prompt tokens as cache reads without double counting and clamps malformed totals', async () => {
  for (const [usageMetadata, expected] of [
    [{ promptTokenCount: 11, candidatesTokenCount: 7, cachedContentTokenCount: 3, thoughtsTokenCount: 2 }, { inputTokens: 8, outputTokens: 9, cacheReadTokens: 3, reasoningTokens: 2 }],
    [{ promptTokenCount: 2, candidatesTokenCount: 4, cachedContentTokenCount: 5 }, { inputTokens: 0, outputTokens: 4, cacheReadTokens: 2 }],
  ] as const) {
    const client = mkClient(async () => Response.json({ candidates: [{ content: { parts: [{ text: 'done' }] }, finishReason: 'STOP' }], usageMetadata }))
    expect((await client.complete(REQ)).usage).toEqual(expected)
  }
})

test('Gemini stream ignores semantic deltas after a finish reason but retains terminal metadata', async () => {
  const client = mkClient(async () => sseEvents([
    { candidates: [{ content: { parts: [{ text: 'before' }] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 2 } },
    { candidates: [{ content: { parts: [{ text: 'after' }] } }], usageMetadata: { promptTokenCount: 4, candidatesTokenCount: 3 } },
  ]))
  expect(await collect(client.stream(REQ))).toEqual([
    { content: 'before', finishReason: 'stop', usage: { inputTokens: 4, outputTokens: 2 } },
    { usage: { inputTokens: 4, outputTokens: 3 } },
  ])
})

test('the native client factory selects direct Gemini and normalizes the official compatibility root', async () => {
  let endpoint = ''
  const client = createLlmClient('gemini-2.0-flash', {}, {
    apiKey: 'test-key', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai/',
    fetchImplementation: async input => { endpoint = String(input); return sseEvents([{ candidates: [{ content: { parts: [{ text: 'native' }] }, finishReason: 'STOP' }] }]) },
  })
  expect(client).toBeInstanceOf(GeminiClient)
  await collect(client.stream(REQ))
  expect(endpoint).toBe('https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse')
})

test('Gemini native completion sends generateContent and normalizes a complete candidate', async () => {
  let endpoint = '', payload: Record<string, unknown> | undefined
  const client = mkClient(async (input, init) => {
    endpoint = String(input)
    payload = JSON.parse(String(init?.body)) as Record<string, unknown>
    return Response.json({
      candidates: [{ content: { parts: [{ text: 'Inspect source.', thought: true, thoughtSignature: 'thought-1' }, { text: 'I will read it.' }, { functionCall: { id: 'call-1', name: 'ReadFile', args: { path: 'README.md' } } }] }, finishReason: 'STOP' }],
      usageMetadata: { promptTokenCount: 12, candidatesTokenCount: 6, cachedContentTokenCount: 2, thoughtsTokenCount: 3 },
    })
  }, { baseUrl: 'https://gemini.test/v1beta' })

  const completion = await client.complete({ model: 'gemini-2.0-flash', messages: [{ role: 'user', content: 'Read the README.' }] })
  expect(endpoint).toBe('https://gemini.test/v1beta/models/gemini-2.0-flash:generateContent')
  expect(payload).toEqual({ contents: [{ role: 'user', parts: [{ text: 'Read the README.' }] }] })
  expect(completion).toEqual({
    content: 'I will read it.', thinking: 'Inspect source.', thinkingSignature: 'thought-1', finishReason: 'stop',
    usage: { inputTokens: 10, outputTokens: 9, cacheReadTokens: 2, reasoningTokens: 3 },
    toolCalls: [{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }],
  })
})

test('Gemini complete and stream failures expose structured status and Retry-After metadata', async () => {
  for (const op of ['complete', 'stream'] as const) {
    const client = mkClient(async () => new Response('quota exhausted', { status: 429, statusText: 'Too Many Requests', headers: { 'Retry-After': '2.5' } }))
    const failure = await (op === 'complete' ? client.complete(REQ) : collect(client.stream(REQ))).catch(e => e as unknown)
    expect(failure).toBeInstanceOf(ProviderError)
    expect((failure as ProviderError).details).toEqual({ status: 429, retryAfterSeconds: 2.5 })
    expect(classifyError(failure)).toMatchObject({ kind: 'rate_limit', retryable: true, suggestedBackoffSeconds: 2.5 })
  }
})

test('Gemini parses Retry-After HTTP dates and ignores malformed values', async () => {
  const retryAt = new Date(Date.now() + 30_000).toUTCString()
  const datedFailure = await mkClient(async () => new Response('unavailable', { status: 503, headers: { 'Retry-After': retryAt } }))
    .complete(REQ).then(() => { throw new Error('expected request to fail') }, e => e as ProviderError)
  expect(datedFailure.details.status).toBe(503)
  expect(datedFailure.details.retryAfterSeconds).toBeGreaterThanOrEqual(28)
  expect(datedFailure.details.retryAfterSeconds).toBeLessThanOrEqual(30)

  const malformedFailure = await collect(mkClient(async () => new Response('slow down', { status: 429, headers: { 'Retry-After': 'later-ish' } })).stream(REQ))
    .then(() => { throw new Error('expected request to fail') }, e => e as ProviderError)
  expect(malformedFailure.details).toEqual({ status: 429 })
  expect(classifyError(malformedFailure).suggestedBackoffSeconds).toBeUndefined()
})

test('Gemini client exposes HTTP failures and malformed SSE JSON as provider errors', async () => {
  await expect(collect(mkClient(async () => new Response('quota exhausted', { status: 429, statusText: 'Too Many Requests' })).stream(REQ)))
    .rejects.toThrow('stream request failed (429 Too Many Requests): quota exhausted')
  await expect(collect(mkClient(async () => textSseResponse('data: {not JSON}\n\n')).stream(REQ)))
    .rejects.toThrow('invalid Gemini SSE JSON: {not JSON}')
})

test('Gemini stream rejects EOF without a finish reason or DONE sentinel', async () => {
  const client = mkClient(async () => textSseResponse(`data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'partial' }] } }] })}\n\n`))
  await expect(collect(client.stream(REQ))).rejects.toThrow('stream ended before a finish reason or [DONE]')
})

test('Gemini fetch aborts surface unchanged instead of being wrapped as provider errors', async () => {
  const abort = new DOMException('The operation was aborted', 'AbortError')
  const client = mkClient(async () => { throw abort }, { baseUrl: 'https://gemini.test/v1beta' })
  await expect(client.complete(REQ)).rejects.toBe(abort)
  await expect(collect(client.stream(REQ))).rejects.toBe(abort)

  const failure = new TypeError('fetch failed')
  const wrapped = await mkClient(async () => { throw failure }, { baseUrl: 'https://gemini.test/v1beta' }).complete(REQ).catch((e: unknown) => e)
  expect(wrapped).toBeInstanceOf(ProviderError)
  expect((wrapped as ProviderError).cause).toBe(failure)
})

test('Gemini conversion rejects tool replies with no resolvable function name', () => {
  expect(() => messagesToGemini([{ role: 'user', content: 'run a tool' }, { role: 'tool', tool_call_id: 'unknown-call', content: 'result' }]))
    .toThrow('Gemini tool response unknown-call is missing its function name')
})

test('Gemini stream keeps duplicate identical function calls with distinct ids', async () => {
  const fc = { functionCall: { name: 'ReadFile', args: { path: 'README.md' } } }
  const client = mkClient(async () => sseEvents([
    { candidates: [{ content: { parts: [fc] } }] },
    { candidates: [{ content: { parts: [fc] }, finishReason: 'STOP' }] },
  ]), { baseUrl: 'https://gemini.test/v1beta' })
  const toolCalls = (await collect(client.stream(REQ)) as { toolCalls?: { id: string; function: { name: string } }[] }[]).flatMap(e => e.toolCalls ?? [])
  expect(toolCalls).toHaveLength(2)
  expect(toolCalls[0]?.id).not.toBe(toolCalls[1]?.id)
  expect(toolCalls[0]).toMatchObject({ type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } })
  expect(toolCalls[1]).toMatchObject({ type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } })
})

test('Gemini stream safety and prompt blocks never release buffered tool calls', async () => {
  for (const blocked of [
    { candidates: [{ content: { parts: [{ text: 'blocked output' }] }, finishReason: 'SAFETY' }] },
    { candidates: [], promptFeedback: { blockReason: 'BLOCKLIST' } },
    { candidates: [{ content: { parts: [{ text: 'blocked output' }] }, finishReason: 'STOP' }], promptFeedback: { blockReason: 'PROHIBITED_CONTENT' } },
  ]) {
    const client = mkClient(async () => sseEvents([
      { candidates: [{ content: { parts: [{ functionCall: { name: 'ReadFile', args: { path: 'README.md' } } }] } }] },
      blocked,
    ]))
    const events: unknown[] = []
    await expect((async () => { for await (const e of client.stream(REQ)) events.push(e) })()).rejects.toBeInstanceOf(ProviderError)
    expect(events).toEqual([])
  }
})

test('Gemini cancellation before fetching and between streamed chunks stops output and releases the body', async () => {
  const controller = new AbortController()
  const abort = new DOMException('cancelled by caller', 'AbortError')
  let calls = 0, cancelled = false
  const enc = new TextEncoder()
  const client = mkClient(async (_input, init) => {
    calls++
    expect(init?.signal).toBe(controller.signal)
    return new Response(new ReadableStream({
      start(s) { s.enqueue(enc.encode('data: {"candidates":[{"content":{"parts":[{"text":"first"}]}}]}\n\n')) },
      pull(s) { s.enqueue(enc.encode('data: {"candidates":[{"content":{"parts":[{"text":"late"}]},"finishReason":"STOP"}]}\n\n')) },
      cancel() { cancelled = true },
    }))
  })
  const stream = client.stream(REQ, controller.signal)
  expect((await stream.next()).value).toEqual({ content: 'first' })
  controller.abort(abort)
  await expect(stream.next()).rejects.toBe(abort)
  expect(cancelled).toBe(true)
  await expect(client.complete(REQ, controller.signal)).rejects.toBe(abort)
  await expect(collect(client.stream(REQ, controller.signal))).rejects.toBe(abort)
  expect(calls).toBe(1)
})

test('Gemini abort cancels a stalled response reader without requiring another provider chunk', async () => {
  const controller = new AbortController()
  let cancelled = false
  const client = mkClient(async () => new Response(new ReadableStream({ cancel() { cancelled = true } })))
  const next = client.stream(REQ, controller.signal).next()
  const abort = new DOMException('caller cancelled', 'AbortError')
  const timer = setTimeout(() => controller.abort(abort), 1)
  try {
    expect(await Promise.race([next, Bun.sleep(100).then(() => 'still waiting')]).catch((e: unknown) => e)).toBe(abort)
    expect(cancelled).toBe(true)
  } finally { clearTimeout(timer) }
})

test('a replayed tool call with no stored signature gets the placeholder, so Gemini 3 accepts old or relayed history', () => {
  const payload = messagesToGemini([
    { role: 'user', content: 'go' },
    { role: 'assistant', content: '', tool_calls: [
      { id: 'a', type: 'function', function: { name: 'GrepTool', arguments: { pattern: 'x' } } },
      { id: 'b', type: 'function', function: { name: 'ReadFile', arguments: { file_path: 'y' } } },
    ] },
    { role: 'tool', tool_call_id: 'a', name: 'GrepTool', content: 'r1' },
    { role: 'tool', tool_call_id: 'b', name: 'ReadFile', content: 'r2' },
  ])
  const calls = payload.contents.find(c => c.role === 'model')!.parts.filter(p => 'functionCall' in p)
  expect(calls[0]).toMatchObject({ thoughtSignature: GEMINI_SKIP_SIGNATURE })
  expect('thoughtSignature' in calls[1]!).toBe(false)
})
